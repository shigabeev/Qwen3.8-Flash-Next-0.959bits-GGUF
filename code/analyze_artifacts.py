"""Audit the real byte counts and encoded tensor formats of completed trials."""

from collections import Counter
import json
import os
from pathlib import Path
import re

from gguf import GGUFReader

from loop import ORIGINAL_TEXT_PARAMS, second_shard


ROUTED = re.compile(r"blk\.\d+\.ffn_(gate_up|gate|down|up)_exps\.(weight|scale|bias)")


def option(command, flag):
    return command[command.index(flag) + 1] if flag in command else None


def files_for(info):
    peer = option(info["command"], "--ple")
    adapter = option(info["command"], "--lora-scaled")
    model = Path(option(info["command"], "-m"))
    files = [model]
    if peer:
        files.append(Path(peer))
    elif model.name.endswith("-00001-of-00002.gguf"):
        files.append(second_shard(model))
    if adapter:
        files.append(Path(adapter.rsplit(":", 1)[0]))
    return files, adapter is not None


def measure(info, files, adapter):
    model = files[0]
    whole_bytes = sum(path.stat().st_size for path in files)
    if whole_bytes != info["model_file_bytes"]:
        raise ValueError(f"The weight files for {info['name']} changed after evaluation")

    reader = GGUFReader(model)
    expert_count = int(reader.fields["qwen4exp.expert_count"].contents())
    routed_count, routed_bytes = 0, 0
    tensor_count, tensor_elements = 0, 0
    encoded_types = Counter()
    routed_types = Counter()
    for path in files:
        file_reader = reader if path == model else GGUFReader(path)
        for tensor in file_reader.tensors:
            tensor_count += 1
            elements = int(tensor.n_elements)
            tensor_elements += elements
            encoded_types[tensor.tensor_type.name] += elements
            if path == model and ROUTED.fullmatch(tensor.name):
                routed_count += elements
                routed_bytes += int(tensor.n_bytes)
                routed_types[tensor.tensor_type.name] += elements
    return {
        "model": str(model), "files": [{"path": str(path), "bytes": path.stat().st_size} for path in files],
        "checkpoint_bytes": whole_bytes, "effective_whole_text_bpw": 8 * whole_bytes / ORIGINAL_TEXT_PARAMS,
        "effective_trunk_bpw": 8 * (model.stat().st_size + (files[-1].stat().st_size if adapter else 0)) / 125_743_653_760,
        "stored_elements": tensor_elements, "file_bits_per_retained_tensor_element": 8 * whole_bytes / tensor_elements,
        "tensor_count": tensor_count, "experts_per_layer": expert_count,
        "routed_elements": routed_count, "routed_payload_bytes": routed_bytes,
        "effective_routed_payload_bpw": 8 * routed_bytes / 120_795_955_200,
        "routed_payload_bits_per_retained_routed_element": 8 * routed_bytes / routed_count,
        "encodings_by_element_count": dict(encoded_types), "routed_encodings_by_element_count": dict(routed_types),
    }


def main():
    target = Path("results/artifact-audit.json")
    previous = {}
    last_audit = None
    if target.is_file():
        previous = json.loads(target.read_text())["trials"]
        last_audit = target.stat().st_mtime_ns
    by_files = {tuple(entry["path"] for entry in row["files"]): row for row in previous.values()}
    entries = {}
    for path in sorted(Path("results").glob("*/model.json")):
        directory = path.parent
        if any(report.is_file() and json.loads(report.read_text()).get("complete")
               for report in (directory / "dev.json", directory / "holdout.json", directory / "plus.json")):
            info = json.loads(path.read_text())
            files, adapter = files_for(info)
            audit_key = tuple(str(file) for file in files)
            cached = by_files.get(audit_key)
            stats = [file.stat() for file in files]
            if (cached and last_audit and cached["checkpoint_bytes"] == info["model_file_bytes"]
                    and all(stat.st_size == saved["bytes"] and stat.st_mtime_ns <= last_audit
                            for stat, saved in zip(stats, cached["files"]))):
                entries[directory.name] = cached
            else:
                entries[directory.name] = measure(info, files, adapter)
    result = {"original_text_parameters": ORIGINAL_TEXT_PARAMS, "trials": entries}
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(target)


if __name__ == "__main__":
    main()
