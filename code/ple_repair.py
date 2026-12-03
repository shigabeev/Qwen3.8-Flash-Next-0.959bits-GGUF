#!/usr/bin/env python3
"""Fit Flash-Next PLE fallbacks and optional projection correction on token IDs."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from gguf import GGMLQuantizationType, GGUFEndian, GGUFReader, GGUFWriter
from gguf.quants import IQ4_NL, dequantize

from ple import OFFSETS, VOCABS, parse_head_ids, read_layout, select_heads
from ple_scores import hash_sequences, load_sequences
from prune import COPY_CHUNK, copy_segment, field_value, store_scalar


def lookup(sequences, model, table, offsets, sizes, heads_per_order):
    eos = int(field_value(model, "qwen4exp.ple.eos_token_id"))
    multipliers = field_value(model, "qwen4exp.ple.layer_multipliers")
    orders = len(offsets) // heads_per_order
    hashes = hash_sequences(sequences, eos, multipliers[:orders + 1])
    width = int(table.shape[0])
    if len(hashes) != orders:
        raise ValueError("Insufficient PLE hash multipliers.")
    activations = np.empty((len(hashes[0]), len(offsets), width), dtype=np.float32)
    for head, (offset, size) in enumerate(zip(offsets, sizes, strict=True)):
        indices = (hashes[head // heads_per_order] % np.uint64(size)).astype(np.int64) + offset
        for start in range(0, len(indices), 512):
            selected = indices[start:start + 512]
            activations[start:start + len(selected), head] = dequantize(table.data[selected], table.tensor_type)
    if not np.isfinite(activations).all():
        raise ValueError("A calibration lookup decoded to a nonfinite vector.")
    return activations


def pack_means(vectors):
    """Fit IQ4_NL's exact codebook, quantizing the scale to F16 before scoring."""
    codebook = np.asarray(IQ4_NL.kvalues, dtype=np.float32)
    blocks = vectors.reshape(-1, 32)
    peak = np.max(np.abs(blocks), axis=1) / 127
    best_error = np.full(len(blocks), np.inf)
    best_scale = np.zeros(len(blocks), dtype=np.float16)
    best_codes = np.zeros(blocks.shape, dtype=np.uint8)
    for initial in (-1.3, -1., -.75, -.5, .5, .75, 1., 1.3):
        scales = peak * initial
        for _ in range(6):
            half_scales = scales.astype(np.float16)
            candidates = half_scales.astype(np.float32)[:, None] * codebook
            codes = np.abs(blocks[:, :, None] - candidates[:, None, :]).argmin(axis=2)
            levels = codebook[codes]
            error = np.square(blocks - half_scales[:, None] * levels).sum(axis=1)
            improved = error < best_error
            best_error[improved] = error[improved]
            best_scale[improved] = half_scales[improved]
            best_codes[improved] = codes[improved]
            scales = (blocks * levels).sum(axis=1) / np.square(levels).sum(axis=1)
    best_scale[peak == 0] = np.float16(0)
    nibbles = best_codes[:, :16] | (best_codes[:, 16:] << np.uint8(4))
    packed = np.column_stack((best_scale.astype("<f2").view(np.uint8).reshape(-1, 2), nibbles))
    return packed.reshape(len(vectors), -1)


def export_ple(source, reader, table, destination, offsets, sizes, kept, packed, row_bytes):
    # Each dropped logical head gets its own one-row vocabulary.
    new_offsets, new_sizes = [], []
    position = 0
    for head, size in enumerate(sizes):
        count = size if head in kept else 1
        new_offsets.append(position)
        new_sizes.append(count)
        position += count
    metadata = {OFFSETS: new_offsets, VOCABS: new_sizes}
    header = bytearray(reader.data[:reader.data_offset])
    store_scalar(header, reader, table.field.parts[-3], 1, position)
    for key, values in metadata.items():
        if key in reader.fields:
            field = reader.fields[key]
            for part, value in zip(field.data, values, strict=True):
                store_scalar(header, reader, field.parts[part], 0, value)
    buffer = memoryview(bytearray(COPY_CHUNK))
    with source.open("rb", buffering=0) as original, destination.open("xb") as output:
        output.write(header)
        for head, count in enumerate(new_sizes):
            if head in kept:
                copy_segment(original, output, table.data_offset + offsets[head] * row_bytes, count * row_bytes, buffer)
            else:
                output.write(packed[head])
        output.write(bytes((-position * row_bytes) % int(reader.alignment)))
    new_table, = GGUFReader(destination).tensors
    if new_table.name != table.name or new_table.tensor_type != table.tensor_type or tuple(new_table.shape) != (int(table.shape[0]), position):
        raise ValueError("Repaired PLE failed GGUF layout validation.")
    for head, offset in enumerate(new_offsets):
        if head in kept:
            for row in (0, new_sizes[head] - 1):
                if not np.array_equal(new_table.data[offset + row], table.data[offsets[head] + row]):
                    raise ValueError("A retained PLE row changed in the exported file.")
        elif not np.array_equal(new_table.data[offset], packed[head]):
            raise ValueError("A fallback PLE row changed in the exported file.")
    return metadata


def fit_ridge(activations, kept, missing, fallback, ridge):
    retained = activations[:, kept, :].reshape(len(activations), -1)
    residual = (activations[:, missing, :] - fallback[missing]).reshape(len(activations), -1)
    gram = retained.T @ retained
    reg = ridge * float(np.trace(gram)) / len(gram)
    if reg <= 0:
        raise ValueError("Retained heads have no activation energy for ridge fitting.")
    gram.flat[::len(gram) + 1] += reg
    return np.linalg.solve(gram, retained.T @ residual)


def export_lora(model, destination, kept, missing, width, num_heads, regression):
    """Project the regression delta onto the original PLE key/value matrices."""
    kept_columns = np.asarray(kept)[:, None] * width + np.arange(width)
    missing_columns = np.asarray(missing)[:, None] * width + np.arange(width)
    rank = kept_columns.size
    axis_selector = np.zeros((rank, width * num_heads), dtype=np.float16)
    axis_selector[np.arange(rank), kept_columns.ravel()] = 1
    writer = GGUFWriter(destination, "qwen4exp")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", float(rank))
    layer, = field_value(model, "qwen4exp.ple.layers")
    tensors = {tensor.name: tensor for tensor in model.tensors}
    for role in ("key", "value"):
        name = f"blk.{layer}.ple_{role}.weight"
        tensor = tensors.get(name)
        if tensor is None or int(tensor.shape[0]) != width * num_heads:
            raise ValueError(f"Missing or incompatible PLE projection {name}.")
        dense = dequantize(tensor.data, tensor.tensor_type)
        correction = (dense[:, missing_columns.ravel()] @ regression.T).astype(np.float16)
        if not np.isfinite(correction).all():
            raise ValueError(f"Nonfinite LoRA correction in {name}.")
        writer.add_tensor(f"{name}.lora_a", axis_selector)
        writer.add_tensor(f"{name}.lora_b", correction)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if len(GGUFReader(destination).tensors) != 4:
        raise ValueError("The exported LoRA adapter must contain two tensor pairs.")
    return rank


def local_metrics(activations, kept, missing, fallback, regression):
    target = activations[:, missing, :].reshape(len(activations), -1)
    means = fallback[missing].ravel()
    residual = target - means
    metrics = {"zero_mse": float(np.mean(np.square(target))),
               "mean_mse": float(np.mean(np.square(residual)))}
    if regression is not None:
        retained = activations[:, kept, :].reshape(len(activations), -1)
        metrics["mean_and_ridge_mse"] = float(np.mean(np.square(residual - retained @ regression)))
    return metrics


def read_tokens(path, limit):
    raw = path.read_bytes()
    return load_sequences(json.loads(raw), limit)[0], hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Original trunk with intact PLE metadata.")
    parser.add_argument("--input", type=Path, required=True, help="Original complete IQ4_NL PLE shard.")
    parser.add_argument("--tokens", type=Path, required=True, help="Separate calibration token IDs JSON.")
    parser.add_argument("--heldout-tokens", type=Path, help="Separate token IDs for local reconstruction validation.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--head-ids", type=parse_head_ids, help="Retained full heads. Defaults to zero retained heads.")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--mean-strength", type=float, default=1.0, help="Shrink the estimated fallback rows toward zero.")
    parser.add_argument("--ridge", type=float, help="Relative ridge penalty. Supplying this also exports a LoRA adapter.")
    args = parser.parse_args()
    if args.max_tokens < 1 or (args.ridge is not None and (not np.isfinite(args.ridge) or args.ridge <= 0 or not args.head_ids)):
        parser.error("Require a positive token limit. Ridge repair also needs retained heads and a positive penalty.")
    if not 0 <= args.mean_strength <= 1:
        parser.error("--mean-strength must be between zero and one.")
    destination = args.output_dir.absolute()
    if destination.exists():
        raise FileExistsError(destination)

    model, reader = GGUFReader(args.model), GGUFReader(args.input)
    table, offsets, sizes, per_order, orders, row_bytes = read_layout(model, reader)
    if table.tensor_type != GGMLQuantizationType.IQ4_NL or reader.endianess != GGUFEndian.LITTLE or min(sizes) <= 1:
        raise ValueError("Repair expects an intact little-endian IQ4_NL table with all heads available.")
    kept = select_heads(0, args.head_ids, None, sizes, per_order, orders)
    missing = [head for head in range(len(sizes)) if head not in kept]
    if not missing:
        raise ValueError("There are no dropped heads to repair.")
    sequences, training_sha = read_tokens(args.tokens, args.max_tokens)
    train = lookup(sequences, model, table, offsets, sizes, per_order)
    means = train.mean(axis=0, dtype=np.float64).astype(np.float32) * np.float32(args.mean_strength)
    packed = pack_means(means)
    fallback = dequantize(packed, table.tensor_type)
    regression = fit_ridge(train, kept, missing, fallback, args.ridge) if args.ridge else None
    run = {"source_model": str(args.model), "source_ple": str(args.input), "retained_heads": kept,
           "mean_heads": missing, "calibration_sha256": training_sha, "calibration_tokens": len(train),
           "mean_strength": args.mean_strength, "ridge_penalty": args.ridge,
           "train_embedding_reconstruction": local_metrics(train, kept, missing, fallback, regression)}
    if args.heldout_tokens:
        hold_seq, hold_sha = read_tokens(args.heldout_tokens, args.max_tokens)
        if hold_sha == training_sha:
            raise ValueError("Held-out token file must differ from calibration.")
        hold = lookup(hold_seq, model, table, offsets, sizes, per_order)
        run.update({"heldout_sha256": hold_sha, "heldout_tokens": len(hold),
                    "heldout_embedding_reconstruction": local_metrics(hold, kept, missing, fallback, regression)})

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ple-repair-", dir=destination.parent) as directory:
        staged = Path(directory) / "repair"
        staged.mkdir()
        ple_output = staged / "repaired.ple.gguf"
        metadata = export_ple(args.input, reader, table, ple_output, offsets, sizes, kept, packed, row_bytes)
        (staged / "ple.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        run["ple_bytes"] = ple_output.stat().st_size
        run["adapter_bytes"] = 0
        if regression is not None:
            adapter = staged / "ple-lora.gguf"
            run["adapter_rank"] = export_lora(model, adapter, kept, missing, int(table.shape[0]), len(sizes), regression)
            run["adapter_bytes"] = adapter.stat().st_size
        run["ple_plus_adapter_bytes"] = run["ple_bytes"] + run["adapter_bytes"]
        (staged / "repair.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.rename(destination)
    print(json.dumps(run, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
