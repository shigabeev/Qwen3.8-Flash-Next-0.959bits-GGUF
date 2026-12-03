"""Small split-GGUF fixture for verifying packed expert pruning and PLE replacement."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter
from gguf.quants import quantize


FIRST = "fixture-00001-of-00002.gguf"
SECOND = "fixture-00002-of-00002.gguf"


def write_fixture(path, shard, tensors, *, split_file=True):
    writer = GGUFWriter(path, "qwen4exp")
    if split_file:
        writer.add_uint16("split.no", shard)
        writer.add_uint16("split.count", 2)
        writer.add_int32("split.tensors.count", 6)
    if shard == 0:
        writer.add_uint32("qwen4exp.expert_count", 4)
        writer.add_uint32("qwen4exp.expert_used_count", 2)
        for key, values in (("head_offsets", [0, 8]), ("head_vocab_sizes", [8, 8])):
            writer.add_key_value(f"qwen4exp.ple.{key}", values, GGUFValueType.ARRAY, GGUFValueType.UINT64)
    for name, values, quant in tensors:
        data = quantize(values, quant) if quant else values
        writer.add_tensor(name, data, raw_dtype=quant)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def tensor_map(reader):
    return {tensor.name: tensor for tensor in reader.tensors}


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        gate = np.arange(4 * 64, dtype=np.float32).reshape(4, 64)
        expert = np.arange(4 * 3 * 64, dtype=np.float32).reshape(4, 3, 64)
        down_quant = getattr(GGMLQuantizationType, "Q2_0", GGMLQuantizationType.Q8_0)
        base_tensors = [
            ("blk.0.ffn_gate_inp.weight", gate, None),
            ("blk.0.ffn_gate_inp.bias", np.arange(4, dtype=np.float32), None),
            ("blk.0.ffn_gate_up_exps.weight", expert, GGMLQuantizationType.Q8_0),
            ("blk.0.ffn_down_exps.weight", expert + 99, down_quant),
            ("token_embd.weight", gate, None),
        ]
        write_fixture(root / FIRST, 0, base_tensors)
        write_fixture(root / SECOND, 1, [("per_layer_token_embd.weight", expert.reshape(-1, 64), None)])

        path = Path(__file__).with_name("prune.py")
        args = [sys.executable, str(path), "--input", str(root / FIRST), "--keep", "2"]
        subprocess.run([*args, "--output", str(root / "pruned")], check=True)
        original = tensor_map(GGUFReader(root / FIRST))
        pruned = GGUFReader(root / "pruned" / FIRST)
        assert pruned.fields["qwen4exp.expert_count"].contents() == 2
        assert pruned.fields["qwen4exp.expert_used_count"].contents() == 2
        assert pruned.fields["split.tensors.count"].contents() == 6
        for name, tensor in tensor_map(pruned).items():
            expected = original[name].data if name == "token_embd.weight" else original[name].data[[2, 3]]
            assert np.array_equal(expected, tensor.data), name
        assert (root / "pruned" / SECOND).samefile(root / SECOND)

        reduced = root / "ple-override.gguf"
        write_fixture(reduced, 1, [("per_layer_token_embd.weight", gate[:1], None)])
        override = root / "ple-override.json"
        override.write_text(json.dumps({
            "qwen4exp.ple.head_offsets": [0, 0], "qwen4exp.ple.head_vocab_sizes": [1, 1],
        }))
        subprocess.run([
            *args, "--output", str(root / "joint"), "--metadata-overrides", str(override),
            "--peer-override", str(reduced),
        ], check=True)
        assert GGUFReader(root / "joint" / FIRST).fields["qwen4exp.ple.head_vocab_sizes"].contents() == [1, 1]
        assert (root / "joint" / SECOND).samefile(reduced)

        imatrix = root / "imatrix.gguf"
        writer = GGUFWriter(imatrix, "qwen4exp")
        writer.add_type("imatrix")
        writer.add_tensor("blk.0.ffn_down_exps.weight.counts", np.array([[3], [1], [4], [2]], dtype=np.float32))
        writer.add_tensor("blk.0.ffn_down_exps.weight.in_sum2", np.array([[4, 3], [0, 1], [1, 2], [9, 2]], dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        scores = root / "scores.json"
        subprocess.run([
            sys.executable, str(path.with_name("imatrix_scores.py")), "--input", str(imatrix), "--output", str(scores),
            "--experts", "4", "--metric", "down-energy",
        ], check=True)
        subprocess.run([*args, "--output", str(root / "calibrated"), "--method", "counts", "--scores", str(scores)], check=True)
        assert json.loads((root / "calibrated" / "allocation.json").read_text())["selected_experts"] == {"0": [0, 3]}

        monolithic = root / "model.gguf"
        write_fixture(monolithic, 0, base_tensors, split_file=False)
        detached = root / "ple.gguf_file"
        write_fixture(detached, 1, [("per_layer_token_embd.weight", gate[:1], None)], split_file=False)
        adapter = root / "adapter.gguf"
        writer = GGUFWriter(adapter, "qwen4exp")
        writer.add_type("adapter")
        writer.add_string("adapter.type", "lora")
        factor_name = "blk.0.ffn_gate_up_exps.weight"
        writer.add_tensor(f"{factor_name}.lora_a", expert[:, :2, :])
        writer.add_tensor(f"{factor_name}.lora_b", expert[:, :, :2].copy())
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        candidate = root / "adapted"
        subprocess.run([
            sys.executable, str(path), "--input", str(monolithic), "--keep", "2",
            "--external-ple", str(detached), "--adapter", str(adapter), "--output", str(candidate),
        ], check=True)
        assert (candidate / detached.name).samefile(detached)
        old_factors, new_factors = tensor_map(GGUFReader(adapter)), tensor_map(GGUFReader(candidate / adapter.name))
        for key, value in new_factors.items():
            assert np.array_equal(value.data, old_factors[key].data[[2, 3]])
        half = root / "adapted-half"
        subprocess.run([
            sys.executable, str(path), "--input", str(monolithic), "--keep", "2",
            "--external-ple", str(detached), "--adapter", str(adapter), "--adapter-f16", "--output", str(half),
        ], check=True)
        for key, value in tensor_map(GGUFReader(half / adapter.name)).items():
            assert value.tensor_type == GGMLQuantizationType.F16
            assert np.array_equal(value.data, old_factors[key].data[[2, 3]].astype(np.float16))
        print(f"PASS: packed Q8_0/{down_quant.name}, router, split and detached PLE, calibrated selection, paired LoRA")


if __name__ == "__main__":
    main()
