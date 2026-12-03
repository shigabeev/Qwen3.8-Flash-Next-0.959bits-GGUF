#!/usr/bin/env python3
"""Copy selected Flash-Next n-gram heads and emit trunk metadata overrides."""

import argparse
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
from gguf import GGML_QUANT_SIZES, GGUFReader
from gguf.quants import dequantize

from prune import COPY_CHUNK, copy_segment, field_value, store_scalar


PLE_NAME = "per_layer_token_embd.weight"
OFFSETS = "qwen4exp.ple.head_offsets"
VOCABS = "qwen4exp.ple.head_vocab_sizes"


def read_layout(model, table):
    if field_value(model, "general.architecture") != "qwen4exp":
        raise ValueError("The trunk must use qwen4exp architecture.")
    if len(table.tensors) != 1 or table.tensors[0].name != PLE_NAME:
        raise ValueError("The input must be a dedicated one-tensor PLE shard.")
    tensor = table.tensors[0]
    if len(tensor.shape) != 2:
        raise ValueError(f"Unexpected PLE tensor dimensions: {tensor.shape}.")
    width, rows = (int(value) for value in tensor.shape)
    width_meta = int(field_value(model, "qwen4exp.embedding_length_per_layer_input", 0))
    if width != width_meta:
        raise ValueError(f"PLE table width {width} does not match trunk width {width_meta}.")

    heads_per_order = int(field_value(model, "qwen4exp.ple.heads_per_ngram", 0))
    num_orders = int(field_value(model, "qwen4exp.ple.ngram_size", 0)) - 1
    heads = heads_per_order * num_orders
    if heads_per_order < 1 or num_orders < 1:
        raise ValueError("The trunk does not declare PLE geometry.")
    offsets = [int(value) for value in field_value(model, OFFSETS, [])]
    vocabs = [int(value) for value in field_value(model, VOCABS, [])]
    if len(offsets) != heads or len(vocabs) != heads:
        raise ValueError("PLE array lengths disagree with the trunk's declared head count.")
    for offset, vocab in zip(offsets, vocabs, strict=True):
        if offset < 0 or vocab < 1 or offset + vocab > rows:
            raise ValueError(f"Invalid head range {offset}:{offset + vocab} for {rows} source rows.")
    intervals = sorted((offset, offset + vocab) for offset, vocab in zip(offsets, vocabs, strict=True) if vocab > 1)
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("The active PLE head ranges overlap.")
    for key, values in ((OFFSETS, offsets), (VOCABS, vocabs)):
        shard_values = field_value(table, key)
        if shard_values is not None and list(shard_values) != values:
            raise ValueError(f"The PLE shard and trunk disagree on {key}.")

    block, block_bytes = GGML_QUANT_SIZES[tensor.tensor_type]
    if width % block != 0:
        raise ValueError("Quantized blocks cross row boundaries.")
    row_bytes = width // block * block_bytes
    if tensor.n_bytes != rows * row_bytes:
        raise ValueError("PLE tensor byte count disagrees with its metadata.")
    return tensor, offsets, vocabs, heads_per_order, num_orders, row_bytes


def select_heads(count, ids, seed, vocabs, heads_per_order, num_orders):
    active = {index for index, vocab in enumerate(vocabs) if vocab > 1}
    if ids is not None:
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= active:
            raise ValueError("Select distinct available head IDs.")
        return sorted(ids)
    if count == 0:
        return []
    if count > len(active) or count % num_orders:
        raise ValueError("--heads must keep the same number of available heads per n-gram order.")
    rng = random.Random(seed) if seed is not None else None
    selected = []
    for order in range(num_orders):
        choices = sorted(head for head in active if head // heads_per_order == order)
        keep = count // num_orders
        if keep > len(choices):
            raise ValueError(f"Only {len(choices)} heads are available in n-gram order {order + 2}.")
        selected.extend(rng.sample(choices, keep) if rng else choices[:keep])
    return sorted(selected)


def plan_table(tensor, offsets, vocabs, keep):
    if len(keep) == len(vocabs):
        return [], offsets, vocabs, int(tensor.shape[-1]), None
    new_offsets = [0] * len(vocabs)
    new_vocabs = [1] * len(vocabs)
    copies = []
    next_row = 1
    for head in keep:
        rows = vocabs[head]
        copies.append((offsets[head], next_row, rows))
        new_offsets[head] = next_row
        new_vocabs[head] = rows
        next_row += rows
    return copies, new_offsets, new_vocabs, next_row, 0


def copy_table(source, target, reader, tensor, copies, rows, zero_row, row_bytes, offsets, vocabs):
    header = bytearray(reader.data[:reader.data_offset])
    dimensions = tensor.field.parts[-3]
    store_scalar(header, reader, dimensions, 1, rows)
    for key, values in ((OFFSETS, offsets), (VOCABS, vocabs)):
        if key not in reader.fields:
            continue
        entry = reader.fields[key]
        if len(entry.data) != len(values):
            raise ValueError(f"Unexpected metadata field layout for {key}.")
        for element, value in zip(entry.data, values, strict=True):
            store_scalar(header, reader, entry.parts[element], 0, value)

    buffer = memoryview(bytearray(COPY_CHUNK))
    with source.open("rb", buffering=0) as original, target.open("xb") as output:
        output.write(header)
        if zero_row is None:
            copy_segment(original, output, tensor.data_offset, tensor.n_bytes, buffer)
        else:
            blank = np.zeros((1, row_bytes), dtype=np.uint8)
            if np.any(dequantize(blank, tensor.tensor_type) != 0):
                raise ValueError(f"An all-zero packed row does not decode to zero for {tensor.tensor_type}.")
            output.write(blank)
            for original_row, new_row, row_count in copies:
                expected = tensor.data_offset + new_row * row_bytes
                if output.tell() != expected:
                    raise OSError("PLE row data disagree with the output head offset.")
                copy_segment(original, output, tensor.data_offset + original_row * row_bytes, row_count * row_bytes, buffer)
        output.write(bytes((-rows * row_bytes) % int(reader.alignment)))


def verify_table(output_path, source, source_tensor, copies, rows, zero_row, row_bytes, offsets, vocabs):
    output = GGUFReader(output_path)
    if len(output.tensors) != 1 or output.tensors[0].name != PLE_NAME:
        raise ValueError("The output contains unexpected tensors.")
    tensor = output.tensors[0]
    if tuple(tensor.shape) != (int(source_tensor.shape[0]), rows) or tensor.tensor_type != source_tensor.tensor_type:
        raise ValueError("The output PLE shape or quantization type changed unexpectedly.")
    if tensor.n_bytes != rows * row_bytes or tensor.data_offset != source_tensor.data_offset:
        raise ValueError("The output has unexpected byte offsets or tensor storage.")
    if set(output.fields) != set(source.fields):
        raise ValueError("The output metadata field set changed.")
    for key, values in ((OFFSETS, offsets), (VOCABS, vocabs)):
        if key in source.fields and list(field_value(output, key)) != values:
            raise ValueError(f"The output metadata did not retain the planned {key}.")
    for key in ("split.no", "split.count", "split.tensors.count", "general.architecture"):
        if field_value(output, key) != field_value(source, key):
            raise ValueError(f"The output metadata unexpectedly changed {key}.")

    packed = tensor.data.view(np.uint8).reshape(rows, row_bytes)
    original = source_tensor.data.view(np.uint8).reshape(int(source_tensor.shape[-1]), row_bytes)
    if zero_row is not None and np.any(packed[zero_row]):
        raise ValueError("The blank PLE row is not all zero bytes.")
    if zero_row is None:
        copies = [(0, 0, rows)]
    for original_row, new_row, length in copies:
        for offset in {0, length // 2, length - 1}:
            if not np.array_equal(original[original_row + offset], packed[new_row + offset]):
                raise ValueError("The packed PLE row sample did not match its source.")


def parse_head_ids(values):
    try:
        return [int(value) for value in values.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated integer head IDs.") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Original standalone PLE tensor shard.")
    parser.add_argument("--model", type=Path, required=True, help="Original trunk containing n-gram metadata.")
    parser.add_argument("--output", type=Path, help="New PLE shard. Preserve the split basename for numbered files.")
    parser.add_argument("--metadata-output", type=Path, help="Replacement PLE arrays to pass to prune.py.")
    parser.add_argument("--seed", type=int, help="Select a reproducible random subset in each n-gram order.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--heads", type=int, choices=(16, 8, 4, 2, 0), help="Keep equal head counts from each order.")
    selection.add_argument("--head-ids", type=parse_head_ids, help="Explicit comma-separated head IDs, e.g. 0,8.")
    parser.add_argument("--dry-run", action="store_true", help="Print the storage estimate and arrays without export.")
    args = parser.parse_args()
    if not args.dry_run and (not args.output or not args.metadata_output):
        parser.error("--output and --metadata-output are required outside dry runs.")
    if args.head_ids is not None and args.seed is not None:
        parser.error("--seed is only used for --heads.")
    source = args.input.resolve(strict=True)
    reader = GGUFReader(source)
    model = GGUFReader(args.model)
    tensor, old_offsets, old_vocabs, heads_per_order, num_orders, row_bytes = read_layout(model, reader)
    kept = select_heads(args.heads, args.head_ids, args.seed, old_vocabs, heads_per_order, num_orders)
    copies, offsets, vocabs, rows, zero_row = plan_table(tensor, old_offsets, old_vocabs, kept)
    metadata = {OFFSETS: offsets, VOCABS: vocabs}
    summary = {
        "source": str(source), "quantization": tensor.tensor_type.name,
        "source_table_bytes": source.stat().st_size, "head_ids": kept, "seed": args.seed,
        "head_geometry": {"rows": rows, "bytes_per_row": row_bytes, "zero_row": zero_row},
        "estimated_table_bytes": tensor.data_offset + rows * row_bytes + (-rows * row_bytes) % int(reader.alignment),
        "metadata_overrides": metadata,
    }
    if not args.dry_run:
        output = args.output.absolute()
        metadata_file = args.metadata_output.absolute()
        if output == metadata_file or output.exists() or metadata_file.exists():
            raise FileExistsError("Both export paths must be separate and available.")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(prefix=".ple-staging-", dir=output.parent) as table_directory,
            tempfile.TemporaryDirectory(prefix=".ple-staging-", dir=metadata_file.parent) as metadata_directory,
        ):
            staged_table = Path(table_directory) / "table.gguf"
            staged_metadata = Path(metadata_directory) / "metadata.json"
            copy_table(source, staged_table, reader, tensor, copies, rows, zero_row, row_bytes, offsets, vocabs)
            verify_table(staged_table, reader, tensor, copies, rows, zero_row, row_bytes, offsets, vocabs)
            if staged_table.stat().st_size != summary["estimated_table_bytes"]:
                raise OSError("Packed PLE file size disagrees with the estimate.")
            staged_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.link(staged_table, output)
            try:
                os.link(staged_metadata, metadata_file)
            except OSError:
                output.unlink()
                raise
        summary.update({"output": str(output), "metadata_output": str(metadata_file), "output_bytes": output.stat().st_size})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
