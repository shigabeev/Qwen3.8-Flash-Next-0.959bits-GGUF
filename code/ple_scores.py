#!/usr/bin/env python3
"""Rank Qwen4Exp PLE heads by lookup energy on separate calibration token sequences."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

from prune import field_value


def contexts(tokens, eos, length):
    """Match the GGUF runtime's EOS reset and missing-predecessor fill."""
    result = [tokens]
    cut = np.zeros(tokens.size, dtype=bool)
    for distance in range(1, length):
        shifted = np.full(tokens.size, eos, dtype=np.uint64)
        if distance < tokens.size:
            shifted[distance:] = tokens[:-distance]
        cut |= shifted == eos
        result.append(np.where(cut, eos, shifted).astype(np.uint64))
    return result


def hash_sequences(sequences, eos, multipliers):
    by_order = [[] for _ in multipliers[1:]]
    for tokens in sequences:
        window = contexts(tokens, eos, len(multipliers))
        mixed = window[0] * np.uint64(multipliers[0])
        for index in range(1, len(window)):
            mixed = mixed ^ (window[index] * np.uint64(multipliers[index]))
            by_order[index - 1].append(mixed)
    return [np.concatenate(values) for values in by_order]


def load_sequences(document, max_tokens):
    if isinstance(document, dict):
        document = document.get("sequences", document.get("tokens"))
    if isinstance(document, list) and document and type(document[0]) is int:
        document = [document]
    if not isinstance(document, list):
        raise ValueError("The token file should contain a token list or an array of token sequences.")
    sequences = []
    consumed = 0
    for sequence in document:
        if not isinstance(sequence, list):
            raise ValueError("Expected each calibration sequence to be a token list.")
        retained = sequence[:max_tokens - consumed]
        if not all(type(token) is int and 0 <= token < 2**32 for token in retained):
            raise ValueError("Calibration tokens must be integer GGUF token IDs.")
        if retained:
            sequences.append(np.asarray(retained, dtype=np.uint64))
            consumed += len(retained)
        if consumed == max_tokens:
            break
    if not sequences:
        raise ValueError("The calibration file contained no usable tokens.")
    return sequences, consumed


def projection_sensitivity(model, layer, width):
    tensors = {tensor.name: tensor for tensor in model.tensors}
    weights = []
    for projection in ("key", "value"):
        name = f"blk.{layer}.ple_{projection}.weight"
        if name not in tensors:
            raise ValueError(f"Expected the PLE projection {name} in the transformer shard.")
        tensor = tensors[name]
        if tensor.data.ndim != 2 or int(tensor.shape[0]) != width:
            raise ValueError(f"Unexpected input width for {name}.")
        norms = np.zeros(width, dtype=np.float64)
        for start in range(0, tensor.data.shape[0], 256):
            rows = dequantize(tensor.data[start:start + 256], tensor.tensor_type)
            norms += np.square(rows, dtype=np.float64).sum(axis=0)
        if not np.isfinite(norms).all() or norms.sum() <= 0:
            raise ValueError(f"Invalid PLE column norms for {name}.")
        weights.append(norms / norms.mean())
    return np.mean(weights, axis=0)


def energy(table, hashes, offset, size, sensitivity):
    indices = (hashes % np.uint64(size)).astype(np.int64) + offset
    rows, counts = np.unique(indices, return_counts=True)
    total = 0.0
    for start in range(0, rows.size, 512):
        selected = rows[start:start + 512]
        values = dequantize(table.data[selected], table.tensor_type)
        squared_norms = np.square(values, dtype=np.float64) @ sensitivity
        total += float(squared_norms @ counts[start:start + len(selected)])
    return {"mean_squared_energy": total / len(hashes), "distinct_rows_touched": int(rows.size)}


def rank_heads(model, table, sequences, metric):
    if field_value(model, "general.architecture") != "qwen4exp":
        raise ValueError("Expected a qwen4exp model.")
    orders = int(field_value(model, "qwen4exp.ple.ngram_size")) - 1
    per_order = int(field_value(model, "qwen4exp.ple.heads_per_ngram"))
    offsets = field_value(model, "qwen4exp.ple.head_offsets")
    sizes = field_value(model, "qwen4exp.ple.head_vocab_sizes")
    multipliers = field_value(model, "qwen4exp.ple.layer_multipliers")[:orders + 1]
    eos = int(field_value(model, "qwen4exp.ple.eos_token_id"))
    layer, = field_value(model, "qwen4exp.ple.layers")
    num_heads = orders * per_order
    width = int(table.shape[0])
    if (not orders or num_heads != len(offsets) or num_heads != len(sizes)
            or len(multipliers) != orders + 1 or table.data.ndim != 2):
        raise ValueError("PLE table and metadata have inconsistent shape.")
    if any(offset < 0 or size <= 0 or offset + size > int(table.shape[1]) for offset, size in zip(offsets, sizes, strict=True)):
        raise ValueError("PLE head metadata addresses rows outside the table.")
    weights = (projection_sensitivity(model, layer, width * num_heads) if metric == "projected-energy"
               else np.ones(width * num_heads, dtype=np.float64)).reshape(num_heads, width)
    hashes = hash_sequences(sequences, eos, multipliers)
    scores = [
        {"head": head, "ngram_order": 2 + head // per_order,
         **energy(table, hashes[head // per_order], offset, size, weights[head])}
        for head, (offset, size) in enumerate(zip(offsets, sizes, strict=True))
    ]
    ordered = sorted(scores, key=lambda item: -item["mean_squared_energy"])
    best_by_order = [next(item["head"] for item in ordered if item["ngram_order"] == order)
                     for order in range(2, orders + 2)]
    sets = {}
    for size in (1, 2, 4, 8):
        if size > num_heads:
            continue
        chosen = list(best_by_order) if size >= orders else []
        for item in ordered:
            if len(chosen) == size:
                break
            if item["head"] not in chosen:
                chosen.append(item["head"])
        sets[size] = sorted(chosen)
    return scores, sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ple", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True, help="Token ID array or {sequences: [[...], ...]} JSON.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metric", choices=("row-energy", "projected-energy"), default="projected-energy")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    raw = args.tokens.read_bytes()
    sequences, consumed = load_sequences(json.loads(raw), args.max_tokens)
    model, ple_reader = GGUFReader(args.model), GGUFReader(args.ple)
    table, = [tensor for tensor in ple_reader.tensors if tensor.name == "per_layer_token_embd.weight"]
    scores, sets = rank_heads(model, table, sequences, args.metric)
    if not all(np.isfinite(item["mean_squared_energy"]) for item in scores):
        raise ValueError("A PLE score was nonfinite.")
    result = {"metric": args.metric, "calibration_tokens": consumed, "token_json_sha256": hashlib.sha256(raw).hexdigest(),
              "heads": scores, "recommended_head_ids": sets}
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(sets))


if __name__ == "__main__":
    main()
