#!/usr/bin/env python3
"""Create a Qwen4Exp GGUF candidate by slicing experts and their router rows."""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFReader, GGUFValueType
from gguf.quants import dequantize


TENSOR_PATTERN = re.compile(
    r"blk\.(\d+)\.(ffn_gate_inp\.(?:weight|bias)|ffn_exp_probs_b\.bias|"
    r"ffn_(?:gate_up|gate|up|down)_exps\.(?:weight|bias|scale))"
)
SPLIT_PATTERN = re.compile(r"(?P<stem>.*)-(?P<shard>\d{5})-of-(?P<count>\d{5})\.gguf")
COPY_CHUNK = 8 * 1024 * 1024
PLE_KEYS = {"qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"}


def field_value(reader, name, default=None):
    field = reader.fields.get(name)
    return field.contents() if field else default


def read_shards(source):
    primary = GGUFReader(source)
    if field_value(primary, "general.architecture") != "qwen4exp":
        raise ValueError("The primary file must use the qwen4exp GGUF architecture.")
    count = int(field_value(primary, "split.count", 1))
    if count == 1:
        return primary, []
    match = SPLIT_PATTERN.fullmatch(source.name)
    if match is None or int(match["shard"]) != 1 or int(match["count"]) != count:
        raise ValueError("Pass the first shard with its original GGUF split filename.")
    if field_value(primary, "split.no") != 0:
        raise ValueError("The first shard should have split.no = 0.")
    other_shards = []
    tensor_count = len(primary.tensors)
    for index in range(2, count + 1):
        peer = source.with_name(f"{match['stem']}-{index:05d}-of-{count:05d}.gguf")
        reader = GGUFReader(peer)
        if field_value(reader, "split.no") != index - 1 or field_value(reader, "split.count") != count:
            raise ValueError(f"Mismatched GGUF split metadata in {peer}.")
        if any(is_expert_name(tensor.name) for tensor in reader.tensors):
            raise ValueError(f"Expert tensors in secondary shard {peer}; this layout is unsupported.")
        tensor_count += len(reader.tensors)
        other_shards.append(peer)
    if field_value(primary, "split.tensors.count") != tensor_count:
        raise ValueError("The split tensor count disagrees with the supplied shards.")
    return primary, other_shards


def is_expert_name(name):
    return TENSOR_PATTERN.fullmatch(name) is not None or (
        name.startswith("blk.") and ("_exps." in name or ".ffn_exp_probs_b." in name)
    )


def expert_layout(reader, experts):
    layers = {}
    tensor_layers = {}
    for tensor in reader.tensors:
        name = tensor.name
        match = TENSOR_PATTERN.fullmatch(name)
        if match is None:
            if is_expert_name(name):
                raise ValueError(f"Unrecognized expert tensor: {name}.")
            continue
        layer, role = int(match[1]), match[2]
        if not tensor.data.ndim or tensor.data.shape[0] != experts or int(tensor.shape[-1]) != experts:
            raise ValueError(f"Expected the leading storage axis of {name} to have {experts} experts.")
        if tensor.n_bytes % experts or (tensor.data.ndim == 1 and GGML_QUANT_SIZES[tensor.tensor_type][0] != 1):
            raise ValueError(f"The packed rows for {name} cannot be separated without requantization.")
        layers.setdefault(layer, {})[role] = tensor
        tensor_layers[name] = layer
    if not layers:
        raise ValueError("The GGUF contains no recognized routed experts.")
    for layer, roles in layers.items():
        base = {"ffn_gate_inp.weight", "ffn_down_exps.weight"}
        split = {"ffn_gate_exps.weight", "ffn_up_exps.weight"}
        if not base <= roles.keys() or not ("ffn_gate_up_exps.weight" in roles or split <= roles.keys()):
            raise ValueError(f"Layer {layer} is missing required router and expert tensors.")
    return layers, tensor_layers


def adapter_layout(path, experts, base_tensor_layers):
    reader = GGUFReader(path)
    if (field_value(reader, "general.type") != "adapter" or field_value(reader, "adapter.type") != "lora"
            or field_value(reader, "general.architecture") != "qwen4exp"):
        raise ValueError("Expected a qwen4exp GGUF LoRA adapter.")
    adapter_tensor_layers = {}
    for tensor in reader.tensors:
        base_name = re.sub(r"\.lora_[ab]$", "", tensor.name)
        if base_name not in base_tensor_layers:
            if is_expert_name(base_name):
                raise ValueError(f"Adapter expert tensor has no matching base weights: {tensor.name}.")
            continue
        if (tensor.data.ndim != 3 or tensor.data.shape[0] != experts or int(tensor.shape[-1]) != experts
                or tensor.n_bytes % experts):
            raise ValueError(f"Expected {experts} packed expert rows in LoRA tensor {tensor.name}.")
        adapter_tensor_layers[tensor.name] = base_tensor_layers[base_name]
    return reader, adapter_tensor_layers


def choose_experts(layers, experts, keep, method, seed, scores_path):
    provided = {}
    if scores_path is not None:
        if method not in {"counts", "explicit"}:
            raise ValueError("--scores is for the counts and explicit methods.")
        document = json.loads(scores_path.read_text())
        key = "selected_experts" if method == "explicit" else "layer_scores"
        provided = document.get(key, document)
        if set(provided) != {str(layer) for layer in layers}:
            raise ValueError("The allocation must cover exactly the routed layer IDs in the source GGUF.")
    elif method in {"counts", "explicit"}:
        raise ValueError(f"--method {method} requires --scores.")

    selected = {}
    rng = np.random.default_rng(seed)
    for layer, roles in sorted(layers.items()):
        if method == "explicit":
            indices = provided[str(layer)]
            if (
                not isinstance(indices, list)
                or len(indices) != keep
                or not all(type(index) is int and 0 <= index < experts for index in indices)
                or len(set(indices)) != keep
            ):
                raise ValueError(f"Layer {layer} must provide exactly {keep} distinct source expert IDs.")
        elif method == "random":
            indices = rng.choice(experts, keep, replace=False).tolist()
        else:
            if method == "router-norm":
                router = roles["ffn_gate_inp.weight"]
                values = dequantize(router.data, router.tensor_type)
                scores = np.linalg.norm(values, axis=-1)
            else:
                scores = np.asarray(provided[str(layer)], dtype=float)
            if scores.shape != (experts,) or not np.isfinite(scores).all():
                raise ValueError(f"Layer {layer} needs {experts} finite scores, got {scores.shape}.")
            indices = np.argsort(-scores, kind="stable")[:keep].tolist()
        selected[layer] = sorted(indices)
    return selected


def store_scalar(header, reader, array, index, value):
    """Write a scalar into a copy of its GGUF header, preserving endian and type."""
    offset = array.ctypes.data - reader.data.ctypes.data + index * array.dtype.itemsize
    encoded = np.asarray(value, dtype=array.dtype).tobytes()
    if offset < 0 or offset + len(encoded) > len(header):
        raise ValueError("A GGUF header view fell outside the metadata region.")
    header[offset : offset + len(encoded)] = encoded


def load_ple_override(reader, peers, override_path, peer_path):
    if override_path is None and peer_path is None:
        return {}, peers
    if override_path is None or peer_path is None or len(peers) != 1:
        raise ValueError("PLE overrides require both files and a source with two GGUF shards.")
    overrides = json.loads(override_path.read_text())
    if set(overrides) != PLE_KEYS:
        raise ValueError("Provide the two qwen4exp.ple head arrays in the override JSON.")
    for key, values in overrides.items():
        field = reader.fields.get(key)
        if field is None or field.types[0] != GGUFValueType.ARRAY:
            raise ValueError(f"Source GGUF has no array metadata for {key}.")
        if (not isinstance(values, list) or len(values) != len(field.data)
                or not all(type(value) is int and 0 <= value < 2**31 for value in values)):
            raise ValueError(f"Override for {key} must preserve the original array length and valid ranges.")

    replacement = GGUFReader(peer_path)
    base_peer = GGUFReader(peers[0])
    if [tensor.name for tensor in replacement.tensors] != [tensor.name for tensor in base_peer.tensors]:
        raise ValueError("Replacement PLE changed the shard tensor names.")
    for key in ("split.no", "split.count", "split.tensors.count"):
        if field_value(replacement, key) != field_value(base_peer, key):
            raise ValueError(f"Replacement PLE has incompatible metadata for {key}.")
    ple = next((tensor for tensor in replacement.tensors if tensor.name == "per_layer_token_embd.weight"), None)
    base_ple = next((tensor for tensor in base_peer.tensors if tensor.name == "per_layer_token_embd.weight"), None)
    if ple is None or base_ple is None or tuple(ple.shape[:-1]) != tuple(base_ple.shape[:-1]):
        raise ValueError("Replacement PLE changed the embedding dimension.")
    offsets = overrides["qwen4exp.ple.head_offsets"]
    sizes = overrides["qwen4exp.ple.head_vocab_sizes"]
    if any(size <= 0 or offset + size > int(ple.shape[-1]) for offset, size in zip(offsets, sizes, strict=True)):
        raise ValueError("Replacement PLE rows do not cover the overridden head ranges.")
    return overrides, [peer_path]


def copy_segment(source, target, offset, length, buffer):
    source.seek(offset)
    while length:
        chunk = buffer[:min(length, len(buffer))]
        received = source.readinto(chunk)
        if not received:
            raise OSError("Unexpected end of GGUF while copying tensor data.")
        target.write(chunk[:received])
        length -= received


def copy_f16_segment(source, target, offset, length, source_dtype):
    target_dtype = np.dtype("f2").newbyteorder(source_dtype.byteorder)
    source.seek(offset)
    while length:
        chunk_size = min(length, COPY_CHUNK)
        chunk = source.read(chunk_size)
        if len(chunk) != chunk_size:
            raise OSError("Unexpected end of F32 adapter tensor.")
        with np.errstate(over="ignore", invalid="ignore"):
            half = np.frombuffer(chunk, dtype=source_dtype).astype(target_dtype)
        if not np.isfinite(half).all():
            raise ValueError("An F32 LoRA factor cannot be represented as finite F16.")
        target.write(memoryview(half).cast("B"))
        length -= chunk_size


def write_candidate(source, target, reader, experts, keep, tensor_layers, selected, overrides, *, to_f16=False):
    header = bytearray(reader.data[:reader.data_offset])
    expert_count = reader.fields.get("qwen4exp.expert_count")
    if expert_count is not None:
        store_scalar(header, reader, expert_count.parts[-1], 0, keep)
    for key, values in overrides.items():
        field = reader.fields[key]
        for index, value in zip(field.data, values, strict=True):
            store_scalar(header, reader, field.parts[index], 0, value)

    alignment = int(reader.alignment)
    next_offset = 0
    segments = []
    for tensor in reader.tensors:
        layout = tensor.field.parts
        dims = layout[-3]
        dtype_field = layout[-2]
        offset_field = layout[-1]
        store_scalar(header, reader, offset_field, 0, next_offset)
        if tensor.name in tensor_layers:
            store_scalar(header, reader, dims, len(dims) - 1, keep)
            row_bytes = tensor.n_bytes // experts
            rows = selected[tensor_layers[tensor.name]]
            slices = [(tensor.data_offset + row * row_bytes, row_bytes) for row in rows]
            length = row_bytes * keep
        else:
            slices = [(tensor.data_offset, tensor.n_bytes)]
            length = tensor.n_bytes
        cast_dtype = None
        if to_f16 and tensor.tensor_type == GGMLQuantizationType.F32:
            cast_dtype = tensor.data.dtype
            length //= 2
            store_scalar(header, reader, dtype_field, 0, GGMLQuantizationType.F16.value)
        padding = (-length) % alignment
        segments.append((slices, padding, cast_dtype))
        next_offset += length + padding

    buffer = memoryview(bytearray(COPY_CHUNK))
    with source.open("rb", buffering=0) as original, target.open("xb") as destination:
        destination.write(header)
        for slices, padding, cast_dtype in segments:
            for offset, length in slices:
                if cast_dtype is None:
                    copy_segment(original, destination, offset, length, buffer)
                else:
                    copy_f16_segment(original, destination, offset, length, cast_dtype)
            destination.write(bytes(padding))
    if target.stat().st_size != reader.data_offset + next_offset:
        raise OSError("GGUF byte count disagree with the candidate header.")


def verify_candidate(reader, candidate, experts, keep, tensor_layers, selected, overrides, *, to_f16=False):
    after = GGUFReader(candidate)
    if "qwen4exp.expert_count" in reader.fields and field_value(after, "qwen4exp.expert_count") != keep:
        raise ValueError("Unexpected number of routed experts in candidate metadata.")
    if set(reader.fields) != set(after.fields):
        raise ValueError("The candidate metadata key set changed.")
    for key, values in overrides.items():
        if field_value(after, key) != values:
            raise ValueError(f"Unexpected PLE metadata when re-reading {candidate}.")
    for original, new in zip(reader.tensors, after.tensors, strict=True):
        cast = to_f16 and original.tensor_type == GGMLQuantizationType.F32
        expected_type = GGMLQuantizationType.F16 if cast else original.tensor_type
        if original.name != new.name or expected_type != new.tensor_type:
            raise ValueError(f"Unexpected tensor name or type when re-reading {candidate}.")
        if original.name in tensor_layers:
            rows = selected[tensor_layers[original.name]]
            if tuple(new.shape) != (*original.shape[:-1], keep):
                raise ValueError(f"Incorrect candidate expert dimension for {original.name}.")
            original_data = original.data.reshape(experts, -1) if cast else original.data.view(np.uint8).reshape(experts, -1)
            new_data = new.data.reshape(keep, -1) if cast else new.data.view(np.uint8).reshape(keep, -1)
            for output_row in {0, len(rows) - 1}:
                expected = original_data[rows[output_row]].astype(new_data.dtype, copy=False)
                if not np.array_equal(new_data[output_row], expected):
                    raise ValueError(f"The candidate changed packed weights in {original.name}.")
        elif not np.array_equal(original.shape, new.shape):
            raise ValueError(f"The candidate changed the shape of {original.name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="The original GGUF or its first shard.")
    parser.add_argument("--output", required=True, type=Path, help="A new directory for the candidate and manifest.")
    parser.add_argument("--keep", required=True, type=int, help="Number of routed experts retained in every layer.")
    parser.add_argument("--method", choices=("router-norm", "random", "counts", "explicit"), default="router-norm")
    parser.add_argument("--scores", type=Path, help="JSON with layer_scores vectors, or selected_experts lists for explicit allocation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metadata-overrides", type=Path, help="PLE metadata override JSON reported by ple.py.")
    parser.add_argument("--peer-override", type=Path, help="Replacement second GGUF shard produced by ple.py.")
    parser.add_argument("--external-ple", type=Path, help="Original detached PLE GGUF when the model is not split.")
    parser.add_argument("--adapter", type=Path, help="Matching GGUF LoRA to slice in the same expert order.")
    parser.add_argument("--adapter-f16", action="store_true", help="Store F32 LoRA factors as F16.")
    parser.add_argument("--dry-run", action="store_true", help="Print allocations and byte estimates without writing a candidate.")
    args = parser.parse_args()

    source = args.input.absolute()
    if not source.is_file():
        raise FileNotFoundError(source)
    reader, peers = read_shards(source)
    if args.external_ple is not None:
        if peers or any(tensor.name == "per_layer_token_embd.weight" for tensor in reader.tensors):
            raise ValueError("The input already contains a PLE shard or tensor.")
        peers = [args.external_ple.absolute()]
    overrides, replacement_peers = load_ple_override(reader, peers, args.metadata_overrides, args.peer_override)
    experts = int(field_value(reader, "qwen4exp.expert_count", 0))
    top_k = int(field_value(reader, "qwen4exp.expert_used_count", 0))
    if not 0 < top_k <= args.keep <= experts or (args.keep == experts and not overrides and not args.adapter_f16):
        raise ValueError(f"Require top-k ({top_k}) <= --keep ({args.keep}) < original expert count ({experts}) unless changing PLE or adapter.")
    if args.adapter_f16 and args.adapter is None:
        raise ValueError("--adapter-f16 requires an adapter file.")
    layers, tensor_layers = expert_layout(reader, experts)
    adapter, adapter_tensor_layers = (adapter_layout(args.adapter, experts, tensor_layers) if args.adapter
                                     else (None, {}))
    selected = choose_experts(layers, experts, args.keep, args.method, args.seed, args.scores)
    removed = sum(tensor.n_bytes // experts * (experts - args.keep)
                  for tensor in reader.tensors if tensor.name in tensor_layers)
    removed_adapter = 0
    adapter_dtype_savings = 0
    if adapter is not None:
        for tensor in adapter.tensors:
            dropped = tensor.n_bytes // experts * (experts - args.keep) if tensor.name in adapter_tensor_layers else 0
            removed_adapter += dropped
            if args.adapter_f16 and tensor.tensor_type == GGMLQuantizationType.F32:
                adapter_dtype_savings += (tensor.n_bytes - dropped) // 2
    source_files = [source, *peers] + ([args.adapter] if args.adapter else [])
    source_sizes = {path.name: path.stat().st_size for path in source_files}
    if len(source_sizes) != len(source_files):
        raise ValueError("Output model filenames would collide.")
    peer_sizes = sum(path.stat().st_size for path in replacement_peers)
    adapter_size = source_sizes[args.adapter.name] - removed_adapter - adapter_dtype_savings if args.adapter else 0
    plan = {
        "source": str(source), "primary_filename": source.name, "method": args.method,
        "seed": args.seed, "source_expert_count": experts, "candidate_expert_count": args.keep,
        "expert_top_k": top_k, "selected_experts": selected, "source_file_bytes": source_sizes,
        "removed_tensor_payload_bytes": removed,
        "removed_adapter_payload_bytes": removed_adapter,
        "adapter_dtype_savings_bytes": adapter_dtype_savings,
        "estimated_candidate_primary_bytes": source_sizes[source.name] - removed,
        "estimated_candidate_total_bytes": source_sizes[source.name] - removed + peer_sizes + adapter_size,
        "external_ple_filename": args.external_ple.name if args.external_ple else None,
        "adapter_filename": args.adapter.name if args.adapter else None,
        "ple_override": str(args.peer_override.resolve()) if args.peer_override else None,
        "ple_metadata_overrides": overrides,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as temp:
        staged = Path(temp) / "candidate"
        staged.mkdir()
        main_shard = staged / source.name
        write_candidate(source, main_shard, reader, experts, args.keep, tensor_layers, selected, overrides)
        verify_candidate(reader, main_shard, experts, args.keep, tensor_layers, selected, overrides)
        if adapter is not None:
            adapter_path = staged / args.adapter.name
            if removed_adapter or adapter_dtype_savings:
                write_candidate(args.adapter, adapter_path, adapter, experts, args.keep, adapter_tensor_layers,
                                selected, {}, to_f16=args.adapter_f16)
                verify_candidate(adapter, adapter_path, experts, args.keep, adapter_tensor_layers,
                                 selected, {}, to_f16=args.adapter_f16)
            else:
                os.link(args.adapter.resolve(strict=True), adapter_path)
        for peer, original_peer in zip(replacement_peers, peers, strict=True):
            try:
                os.link(peer.resolve(strict=True), staged / original_peer.name)
            except OSError as error:
                raise OSError(f"Could not hard-link {peer}; keep candidates and shards on the same filesystem.") from error
        plan["candidate_file_bytes"] = {path.name: path.stat().st_size for path in staged.iterdir()}
        plan["candidate_primary_bytes"] = plan["candidate_file_bytes"][source.name]
        plan["candidate_total_bytes"] = sum(plan["candidate_file_bytes"].values())
        (staged / "allocation.json").write_text(json.dumps(plan, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    print(f"Wrote {output / source.name} ({plan['candidate_total_bytes']:,} total model bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
