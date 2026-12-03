#!/usr/bin/env python3
"""Export the pinned REAP16 donor and calibrated PLE with or without its F16 adapter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from gguf import GGMLQuantizationType, GGUFReader
import ple
import prune

REPO = "anik-jha/Qwen3.8-Flash-Next-16GB-GGUF"
REVISION = "34541a95416402e67e5f066023e58fa60d5bc10a"
TEXT_PARAMETERS = 176_943_899_520
SC117 = Path("/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf")
FIRST = "-00001-of-00002.gguf"
SECOND = "-00002-of-00002.gguf"
REQUIRED_HEADS = {3, 15}


def verified_inputs(manifest):
    record = json.loads(manifest.read_text())
    if (record["repo"], record["revision"]) != (REPO, REVISION):
        raise ValueError("The REAP16 donor is not the pinned recovery release")
    model, adapter = (Path(file["path"]) for file in record["files"])
    for path, file in zip((model, adapter), record["files"], strict=True):
        if path.stat().st_size != file["bytes"]:
            raise ValueError(f"The downloaded file has the wrong size: {path}")
    return model, adapter


def calibrated_heads(ranking, original_sizes, per_order, orders):
    if orders != 2 or per_order < 2 or len(original_sizes) != 2 * per_order:
        raise ValueError("Four-head allocation requires two PLE orders with at least two heads each")
    scores = {}
    for item in ranking["heads"]:
        head, order = item["head"], item["ngram_order"]
        energy = item["mean_squared_energy"]
        if type(head) is not int or not 0 <= head < len(original_sizes) or head in scores:
            raise ValueError("Invalid or duplicate head in the calibration ranking")
        if order != 2 + head // per_order or not math.isfinite(energy) or energy < 0:
            raise ValueError(f"Invalid projected energy for head {head}")
        scores[head] = energy
    if set(scores) != set(range(len(original_sizes))) or not REQUIRED_HEADS <= scores.keys():
        raise ValueError("The projected-energy calibration must cover the full PLE table")
    selected = []
    for order in range(orders):
        choices = [head for head, size in enumerate(original_sizes)
                   if head // per_order == order and size > 1]
        mandatory = sorted(REQUIRED_HEADS.intersection(choices))
        if len(mandatory) != 1:
            raise ValueError("Keep one original head in each of the two PLE orders")
        extras = sorted(set(choices) - REQUIRED_HEADS, key=lambda head: (-scores[head], head))
        if not extras:
            raise ValueError(f"No additional active PLE head in order {order + 2}")
        selected.extend(mandatory + extras[:1])
    return sorted(selected)


def file_stats(path, role):
    return {"role": role, "path": str(path.resolve()), "bytes": path.stat().st_size}


def variant(files):
    total = sum(part["bytes"] for part in files)
    if 8 * total >= TEXT_PARAMETERS:
        raise ValueError(f"REAP16 candidate uses {total:,} bytes and exceeds the strict 1 BPW budget")
    return {"files": files, "total_bytes": total, "effective_bpw": 8 * total / TEXT_PARAMETERS}


def run(module, *args):
    subprocess.run([sys.executable, module.__file__, *(str(value) for value in args)],
                   check=True, stdout=sys.stderr)


def build(args):
    model, adapter = verified_inputs(args.manifest)
    source = args.sc117
    if not source.name.endswith(FIRST):
        raise ValueError("Pass the first shard of the complete SC117 reference")
    source_ple = source.with_name(source.name.removesuffix(FIRST) + SECOND)
    payload = args.ranking.read_bytes()
    ranking = json.loads(payload)
    primary = GGUFReader(model)
    reference = GGUFReader(source)
    _, offsets, sizes, per_order, orders, _ = ple.read_layout(reference, GGUFReader(source_ple))
    for key in (ple.OFFSETS, ple.VOCABS, "qwen4exp.ple.eos_token_id",
                "qwen4exp.ple.layer_multipliers", "qwen4exp.ple.layers"):
        if prune.field_value(reference, key) != prune.field_value(primary, key):
            raise ValueError(f"The donor changes SC117's original PLE geometry for {key}")
    if prune.field_value(primary, ple.OFFSETS) != offsets:
        raise ValueError("The donor's lookup offsets differ from the PLE input")
    experts = int(prune.field_value(primary, "qwen4exp.expert_count", 0))
    if experts <= 0:
        raise ValueError("The donor has no routed expert count in GGUF metadata")
    layers, _ = prune.expert_layout(primary, experts)
    head_ids = calibrated_heads(ranking, sizes, per_order, orders)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".reap16-", dir=output.parent) as directory:
        work = Path(directory)
        table = work / "four-head.ple.gguf"
        metadata = work / "ple.json"
        identity = work / "expert-identity.json"
        selected = {str(layer): list(range(experts)) for layer in sorted(layers)}
        identity.write_text(json.dumps({"selected_experts": selected}) + "\n")
        run(ple, "--input", source_ple, "--model", model, "--head-ids", ",".join(map(str, head_ids)),
            "--output", table, "--metadata-output", metadata)
        staged = work / "export"
        run(prune, "--input", model, "--external-ple", source_ple, "--peer-override", table,
            "--metadata-overrides", metadata, "--adapter", adapter, "--adapter-f16", "--keep", experts,
            "--method", "explicit", "--scores", identity, "--output", staged)
        parts = [
            file_stats(staged / model.name, "model"),
            file_stats(staged / source_ple.name, "ple"),
            file_stats(staged / adapter.name, "lora"),
        ]
        for part in parts:
            part["path"] = str(output / Path(part["path"]).name)
        cast_reader = GGUFReader(staged / adapter.name)
        if (not cast_reader.tensors or any(t.tensor_type == GGMLQuantizationType.F32 for t in cast_reader.tensors)
                or not any(t.tensor_type == GGMLQuantizationType.F16 for t in cast_reader.tensors)):
            raise ValueError("The recovery adapter did not export as F16")
        ranks = sorted(set(int(t.shape[1]) for t in cast_reader.tensors if t.name.endswith(".lora_a")))
        if not ranks:
            raise ValueError("The exported adapter contains no LoRA A matrices")
        allocation_path = staged / "allocation.json"
        allocation = json.loads(allocation_path.read_text())
        if allocation["selected_experts"] != selected:
            raise ValueError("Packed rows are out of order or some donor experts were removed")
        allocation["ple_override"] = parts[1]["path"]
        allocation_path.write_text(json.dumps(allocation, indent=2) + "\n")
        report = {
            "repo": REPO, "revision": REVISION, "expert_count": experts, "routed_layers": len(layers),
            "heads": head_ids, "ranking_sha256": hashlib.sha256(payload).hexdigest(),
            "ranking_metric": ranking.get("metric"), "base_ple": str(source_ple),
            "adapter_ranks": ranks, "source_adapter_bytes": adapter.stat().st_size,
            "text_parameters": TEXT_PARAMETERS, "without_adapter": variant(parts[:2]), "with_adapter": variant(parts),
        }
        (staged / "build.json").write_text(json.dumps(report, indent=2) + "\n")
        staged.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("recovery/models/reap16/download.json"))
    parser.add_argument("--ranking", type=Path, default=Path("calibration/sc117-ple-ranking.json"))
    parser.add_argument("--output", type=Path, default=Path("recovery/candidates/reap16-eall-h4-f16"))
    parser.add_argument("--sc117", type=Path, default=SC117)
    args = parser.parse_args()
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
