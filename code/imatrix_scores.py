#!/usr/bin/env python3
"""Convert a llama-imatrix GGUF to per-layer router scores for prune.py."""

import argparse
import json
from pathlib import Path
import re

from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np


IMATRIX_TENSOR = re.compile(
    r"blk\.(\d+)\.ffn_(down|gate_up|up)_exps(?:\.weight)?\.(counts|in_sum2)"
)


def percentile(values):
    unique, ranks = np.unique(values, return_inverse=True)
    return ranks / max(len(unique) - 1, 1)


def projected_energy(tensor, activations, sample_rows, rng):
    dimensions = tuple(int(size) for size in tensor.shape)
    if len(dimensions) != 3 or activations.shape != (dimensions[2], dimensions[0]):
        raise ValueError(f"Model tensor {tensor.name} does not match its imatrix activation shape.")
    _, outputs, experts = dimensions
    if tuple(tensor.data.shape[:2]) != (experts, outputs):
        raise ValueError(f"Expected packed expert/output rows in {tensor.name}.")
    sample_rows = min(sample_rows, outputs)
    selected = np.sort(rng.choice(outputs, sample_rows, replace=False))
    estimates = np.empty(experts, dtype=np.float64)
    for start in range(0, experts, 32):
        end = min(start + 32, experts)
        packed = np.take(tensor.data[start:end], selected, axis=1)
        dense = dequantize(packed, tensor.tensor_type)
        column_energy = np.square(dense, dtype=np.float32).sum(axis=1, dtype=np.float64)
        estimates[start:end] = np.einsum("ei,ei->e", activations[start:end], column_energy)
    estimates *= outputs / sample_rows
    if not np.isfinite(estimates).all() or estimates.sum() <= 0:
        raise ValueError(f"Could not estimate finite positive output energy for {tensor.name}.")
    return estimates, selected.tolist()


def convert(imatrix, experts, metric, model=None, sample_rows=64, seed=42):
    reader = GGUFReader(imatrix)
    kind = reader.fields.get("general.type")
    if kind is None or kind.contents() != "imatrix":
        raise ValueError("Expected llama-imatrix's GGUF output, rather than its legacy binary format.")
    layers = {}
    for tensor in reader.tensors:
        match = IMATRIX_TENSOR.fullmatch(tensor.name)
        if match:
            layer, role, measurement = int(match[1]), match[2], match[3]
            layers.setdefault(layer, {}).setdefault(role, {})[measurement] = tensor.data
    if not layers:
        raise ValueError("No routed expert activation statistics found in imatrix.")

    down_tensors = {}
    rng = np.random.default_rng(seed)
    if metric == "diagonal-output-energy":
        if model is None or sample_rows < 1:
            raise ValueError("Diagonal output energy requires --model and positive --sample-rows.")
        model_reader = GGUFReader(model)
        expert_field = model_reader.fields.get("qwen4exp.expert_count")
        if expert_field is None or int(expert_field.contents()) != experts:
            raise ValueError("The calibration model must declare the same number of experts as its imatrix.")
        down_names = {f"blk.{layer}.ffn_down_exps.weight": layer for layer in layers}
        down_tensors = {down_names[tensor.name]: tensor for tensor in model_reader.tensors if tensor.name in down_names}
        if down_tensors.keys() != layers.keys():
            raise ValueError("A calibrated routed layer is missing its packed down-projection tensor.")

    scores = {}
    diagnostics = {}
    for layer, roles in sorted(layers.items()):
        stats = next((roles[role] for role in ("down", "gate_up", "up")
                      if role in roles and "counts" in roles[role]), None)
        if stats is None:
            raise ValueError(f"No per-expert activation counts in layer {layer}.")
        counts = np.asarray(stats["counts"], dtype=np.float64).reshape(-1)
        if counts.shape != (experts,) or not np.isfinite(counts).all() or counts.sum() <= 0 or counts.min() < 0:
            raise ValueError(f"Invalid imatrix counts in layer {layer} for {experts} source experts.")
        layer_diagnostics = {
            "route_assignments": int(counts.sum()),
            "experts_touched": int(np.count_nonzero(counts)),
            "expert_count": experts,
        }
        if metric == "counts":
            values = counts
        else:
            down = roles.get("down", {}).get("in_sum2")
            if down is None or down.ndim != 2 or down.shape[0] != experts:
                raise ValueError(f"Layer {layer} lacks per-expert down-projection activation energy.")
            down = np.asarray(down, dtype=np.float64)
            if not np.isfinite(down).all() or down.sum() <= 0 or down.min() < 0:
                raise ValueError(f"Invalid down-projection activation energy in layer {layer}.")
            if metric == "diagonal-output-energy":
                values, sampled = projected_energy(down_tensors[layer], down, sample_rows, rng)
                layer_diagnostics["sampled_output_rows"] = sampled
            else:
                energy = down.sum(axis=1)
                values = energy if metric == "down-energy" else 0.5 * (percentile(counts) + percentile(energy))
        scores[layer] = values.tolist()
        diagnostics[layer] = layer_diagnostics
    result = {"imatrix": str(imatrix.resolve()), "metric": metric, "layer_scores": scores,
              "layers": diagnostics}
    if metric == "diagonal-output-energy":
        result["model"] = str(model.resolve())
        result["sample_rows"] = sample_rows
        result["seed"] = seed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--metric", choices=("counts", "down-energy", "blend", "diagonal-output-energy"), default="counts")
    parser.add_argument("--model", type=Path, help="The exact model used to generate the imatrix. Required for diagonal output energy.")
    parser.add_argument("--sample-rows", type=int, default=64, help="Output rows sampled per expert for diagonal output energy.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = convert(args.input, args.experts, args.metric, args.model, args.sample_rows, args.seed)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.metric} scores for {len(result['layers'])} layers to {args.output}")


if __name__ == "__main__":
    main()
