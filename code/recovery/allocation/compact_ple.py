#!/usr/bin/env python3
"""Reallocate the Flash-Next PLE budget over all, or selected, modulo hash tables."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile

from gguf import GGUFReader
from gguf.quants import dequantize
import numpy as np

from ple import OFFSETS, VOCABS, parse_head_ids, read_layout
from ple_scores import hash_sequences, load_sequences
from prune import COPY_CHUNK, copy_segment, field_value, store_scalar


def prime_at_most(size):
    if size < 2:
        raise ValueError("A compact head must have at least two rows")
    for candidate in range(size - (size % 2 == 0), 2, -2):
        if all(candidate % factor for factor in range(3, math.isqrt(candidate) + 1, 2)):
            return candidate
    return 2


def head_plan(original_sizes, active, copy_full, table_bytes, header_bytes, alignment, row_bytes):
    available_rows = ((table_bytes - header_bytes) // alignment * alignment) // row_bytes
    compact = sorted(set(active) - set(copy_full))
    assigned = {head: original_sizes[head] for head in copy_full}
    available_rows -= sum(assigned.values()) + (len(active) != len(original_sizes))
    if available_rows < 0 or (compact and available_rows < 3 * len(compact)):
        raise ValueError("The byte limit cannot fit the requested heads")
    for head in compact:
        upper = min(available_rows // len(compact), original_sizes[head] - 1)
        while True:
            size = prime_at_most(upper)
            if size not in assigned.values():
                break
            upper = size - 1
        assigned[head] = size
    offsets = [0] * len(original_sizes)
    sizes = [1] * len(original_sizes)
    position = int(len(active) != len(original_sizes))
    for head, size in sorted(assigned.items()):
        offsets[head] = position
        sizes[head] = size
        position += size
    data_bytes = position * row_bytes
    file_bytes = header_bytes + data_bytes + (-data_bytes % alignment)
    if file_bytes > table_bytes:
        raise ValueError("The plan exceeds the requested byte limit")
    return offsets, sizes, position, file_bytes


def choose_rows(hashes, original_size, size):
    """For each compact bucket pick the original row with greatest observed mass."""
    old = hashes % np.uint64(original_size)
    new = hashes % np.uint64(size)
    keys, counts = np.unique(new * np.uint64(original_size) + old, return_counts=True)
    original_rows = (keys % np.uint64(original_size)).astype(np.int64)
    compact_rows = (keys // np.uint64(original_size)).astype(np.int64)
    order = np.lexsort((original_rows, -counts, compact_rows))
    first = np.r_[True, np.diff(compact_rows[order]) != 0]
    chosen = order[first]
    return compact_rows[chosen], original_rows[chosen]


def score_hits(hashes, original_size, size, compact_rows, original_rows):
    expected = hashes % np.uint64(original_size)
    wanted = (hashes % np.uint64(size)).astype(np.int64)
    positions = np.searchsorted(compact_rows, wanted)
    valid = positions < len(compact_rows)
    positions = np.minimum(positions, len(compact_rows) - 1)
    found = valid & (compact_rows[positions] == wanted)
    matched = found & (original_rows[positions] == expected)
    return {"tokens": int(len(hashes)), "exact": int(matched.sum()),
            "wrong_or_collision": int(found.sum() - matched.sum()), "zero": int((~found).sum())}


def read_hashes(path, model, orders, limit):
    payload = path.read_bytes()
    sequences, _ = load_sequences(json.loads(payload), limit)
    eos = int(field_value(model, "qwen4exp.ple.eos_token_id"))
    multipliers = field_value(model, "qwen4exp.ple.layer_multipliers")[:orders + 1]
    if len(multipliers) != orders + 1:
        raise ValueError("Trunk lacks enough hash multipliers for these PLE heads")
    return hash_sequences(sequences, eos, multipliers), hashlib.sha256(payload).hexdigest()


def prepare_header(reader, tensor, rows, metadata):
    header = bytearray(reader.data[:reader.data_offset])
    store_scalar(header, reader, tensor.field.parts[-3], 1, rows)
    for key, values in metadata.items():
        if key in reader.fields:
            field = reader.fields[key]
            for part, value in zip(field.data, values, strict=True):
                store_scalar(header, reader, field.parts[part], 0, value)
    return header


def write_table(destination, original_path, reader, tensor, metadata, old_offsets,
                old_sizes, rows, file_bytes, mapping, row_bytes):
    with destination.open("xb") as handle:
        handle.write(prepare_header(reader, tensor, rows, metadata))
        handle.truncate(file_bytes)

    packed = np.memmap(destination, mode="r+", dtype=np.uint8,
                       offset=tensor.data_offset, shape=(rows, row_bytes))
    original = tensor.data.view(np.uint8).reshape(int(tensor.shape[-1]), row_bytes)
    subset = 32768
    for head, (offset, size) in enumerate(zip(metadata[OFFSETS], metadata[VOCABS], strict=True)):
        if size == 1:
            continue
        source_offset = old_offsets[head]
        if size == old_sizes[head]:
            buffer = memoryview(bytearray(COPY_CHUNK))
            with original_path.open("rb", buffering=0) as src, destination.open("r+b", buffering=0) as dst:
                dst.seek(tensor.data_offset + offset * row_bytes)
                copy_segment(src, dst, tensor.data_offset + source_offset * row_bytes, size * row_bytes, buffer)
            continue
        buckets, old = mapping[head]
        ordering = np.argsort(old, kind="stable")
        for start in range(0, len(old), subset):
            selected = ordering[start:start + subset]
            packed[offset + buckets[selected]] = original[source_offset + old[selected]]
    packed.flush()
    del packed

    checked = GGUFReader(destination)
    after, = checked.tensors
    if (after.name != tensor.name or tuple(after.shape) != (int(tensor.shape[0]), rows)
            or after.tensor_type != tensor.tensor_type or destination.stat().st_size != file_bytes):
        raise ValueError("A compact table could not be read back with the expected geometry")
    if set(checked.fields) != set(reader.fields) or after.data_offset != tensor.data_offset:
        raise ValueError("Unexpected GGUF metadata changes in the compact table")
    for key, values in metadata.items():
        if key in checked.fields and field_value(checked, key) != values:
            raise ValueError(f"Could not verify compact metadata for {key}")
    for head, (bucket, old) in mapping.items():
        samples = np.unique(np.linspace(0, len(bucket)-1, min(len(bucket), 7), dtype=int))
        after_rows = bucket[samples] + metadata[OFFSETS][head]
        original_rows = old[samples] + old_offsets[head]
        if not np.array_equal(after.data[after_rows], tensor.data[original_rows]):
            raise ValueError(f"Packed row bytes changed on head {head}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Original trunk with intact PLE metadata.")
    parser.add_argument("--input", type=Path, required=True, help="Original PLE shard.")
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--heldout-tokens", type=Path)
    parser.add_argument("--table-max-bytes", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=500000)
    parser.add_argument("--heads", type=parse_head_ids, help="Active logical IDs. Defaults to keeping every head.")
    parser.add_argument("--full-heads", type=parse_head_ids, default=[],
                        help="Copy specified active heads in full and share remaining bytes among compact heads.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.table_max_bytes <= 0 or args.max_tokens <= 0:
        parser.error("Byte and token caps must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    model, reader = GGUFReader(args.model), GGUFReader(args.input)
    tensor, old_offsets, old_sizes, per_order, orders, row_bytes = read_layout(model, reader)
    active = args.heads if args.heads is not None else list(range(len(old_sizes)))
    full = args.full_heads
    if (not active or len(active) != len(set(active)) or len(full) != len(set(full))
            or not set(full) <= set(active) <= set(range(len(old_sizes))) or min(old_sizes) < 2):
        raise ValueError("Pass distinct active/full head IDs and use an intact source PLE table")
    if np.any(dequantize(np.zeros((1, row_bytes), dtype=np.uint8), tensor.tensor_type)):
        raise ValueError("The source quantization does not decode all-zero packed rows to zero")
    offsets, sizes, rows, planned_bytes = head_plan(old_sizes, active, full, args.table_max_bytes,
                                                   tensor.data_offset, int(reader.alignment), row_bytes)
    training, train_sha = read_hashes(args.tokens, model, orders, args.max_tokens)
    validation, valid_sha = read_hashes(args.heldout_tokens, model, orders, args.max_tokens) if args.heldout_tokens else (None, None)
    if train_sha == valid_sha:
        raise ValueError("Use a different token file for held-out coverage")
    metadata = {OFFSETS: offsets, VOCABS: sizes}
    rows_by_head, diagnostics = {}, {}
    for head in sorted(set(active) - set(full)):
        hashes = training[head // per_order]
        bucket, old = choose_rows(hashes, old_sizes[head], sizes[head])
        rows_by_head[head] = (bucket, old)
        diagnostics[str(head)] = {"rows_written": int(len(bucket)),
                                  "train": score_hits(hashes, old_sizes[head], sizes[head], bucket, old)}
        if validation is not None:
            diagnostics[str(head)]["heldout"] = score_hits(validation[head // per_order], old_sizes[head],
                                                           sizes[head], bucket, old)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".compact-ple-", dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / "export"
        stage.mkdir()
        write_table(stage / "compact.ple.gguf", args.input, reader, tensor, metadata, old_offsets,
                    old_sizes, rows, planned_bytes, rows_by_head, row_bytes)
        (stage / "ple.json").write_text(json.dumps(metadata, indent=2) + "\n")
        report = {"table_bytes": planned_bytes, "active_heads": sorted(active), "full_heads": sorted(full),
                  "original_sizes": old_sizes, "sizes": sizes, "row_bytes": row_bytes,
                  "training_sha256": train_sha, "validation_sha256": valid_sha, "coverage": diagnostics}
        (stage / "compact.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(args.output_dir)
    print(f"Wrote {len(active)} heads using {planned_bytes:,} table bytes to {args.output_dir}")


if __name__ == "__main__":
    main()
