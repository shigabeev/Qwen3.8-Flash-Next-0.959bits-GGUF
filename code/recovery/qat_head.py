"""Train a Q8_0 Flash-Next output head against cached teacher distributions."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize, quantize


Q8 = GGMLQuantizationType.Q8_0
ORIGINAL_TEXT_ELEMENTS = 176_943_899_520
EXCLUSIVE_BYTE_LIMIT = ORIGINAL_TEXT_ELEMENTS // 8
HEAD = "output.weight"
COPY_CHUNK = 8 * 1024 * 1024


def capture_array(directory, name, dtype, shape):
    path = directory / name
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"{path} does not contain {shape} values of type {dtype}")
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def read_captures(teacher, student):
    parts = [(directory / "shape.txt").read_text().split() for directory in (teacher, student)]
    if any(len(meta) != 6 for meta in parts):
        raise ValueError("Invalid teacher or student capture schema")
    n, vocab, hidden, top_k = map(int, parts[0][:4])
    temperature = float(parts[0][4])
    if not (n >= 2 and 0 < top_k < vocab and hidden > 0 and np.isfinite(temperature) and temperature > 0):
        raise ValueError("Invalid teacher capture dimensions or temperature")
    if parts[0][:3] != parts[1][:3] or parts[0][5] != "0" or parts[1][5] != "1":
        raise ValueError("Teacher and student captures are incompatible")
    rows = capture_array(teacher, "rows.i32", "<i4", (n, 3))
    student_rows = capture_array(student, "rows.i32", "<i4", (n, 3))
    if not np.array_equal(rows, student_rows):
        raise ValueError("Teacher and student disagreed on captured sequences, positions, or targets")
    ids = capture_array(teacher, "teacher_ids.i32", "<i4", (n, top_k))
    probs = capture_array(teacher, "teacher_prob.f32", "<f4", (n, top_k + 1))
    if np.min(ids) < 0 or np.max(ids) >= vocab:
        raise ValueError("Teacher IDs are outside the vocabulary")
    if not (np.isfinite(probs).all() and np.min(probs) >= 0 and np.allclose(probs.sum(1), 1, atol=1e-4)):
        raise ValueError("Teacher probabilities are invalid")
    hidden_states = capture_array(student, "hidden.f16", "<f2", (n, hidden))
    logits = capture_array(student, "logits.f16", "<f2", (n, vocab))
    return rows, ids, probs, hidden_states, logits, temperature


def partition(rows, seed, validation_fraction):
    sequence_ids = np.unique(rows[:, 0])
    if len(sequence_ids) < 2:
        raise ValueError("At least two independent sequences are needed for a fixed holdout")
    count_val = min(len(sequence_ids) - 1, max(1, round(len(sequence_ids) * validation_fraction)))
    rng = np.random.default_rng(seed)
    on_validation = np.isin(rows[:, 0], rng.permutation(sequence_ids)[:count_val])
    return np.flatnonzero(~on_validation), np.flatnonzero(on_validation)


def selected_rows(reader, train, ids, probs, vocab, count, forced):
    if count < 1:
        raise ValueError("Train row count must be positive")
    for name in ("eos_token_id", "eot_token_id", "eom_token_id"):
        field = reader.fields.get(f"tokenizer.ggml.{name}")
        if field is not None:
            token = int(field.contents())
            if 0 <= token < vocab:
                forced = [*forced, token]
    if any(token < 0 or token >= vocab for token in forced):
        raise ValueError("Forced train row is outside the vocabulary")
    special = sorted(set(forced))
    if min(count, vocab) < len(special):
        raise ValueError("There are more forced rows than the requested train row count")
    mass = np.zeros(vocab, dtype=np.float64)
    for start in range(0, len(train), 4096):
        index = train[start:start + 4096]
        tokens = ids[index].reshape(-1)
        weights = probs[index, :-1].reshape(-1)
        mass += np.bincount(tokens, weights=weights, minlength=vocab)
    mass[special] = -1.0
    ranked = np.argsort(-mass, kind="stable")[:min(count, vocab) - len(special)]
    return np.sort(np.concatenate([np.array(special, dtype=np.int64), ranked])), special


def fake_q8_0(master):
    with torch.no_grad():
        blocks = master.reshape(-1, 32)
        scale = blocks.abs().amax(1, keepdim=True) / 127
        inverse = torch.where(scale > 0, scale.reciprocal(), 0)
        raw = blocks * inverse
        absolute = raw.abs()
        floored = absolute.floor()
        integer = raw.sign() * (floored + (2 * (absolute - floored)).floor())
        decoded = integer * scale.to(torch.float16).to(torch.float32)
    return decoded.reshape_as(master) + (master - master.detach())


def to_device(array, device, dtype=None):
    return torch.as_tensor(np.array(array, copy=True), device=device, dtype=dtype)


def check_capture_head(tensor, features, logits, seed):
    rng = np.random.default_rng(seed)
    hidden_rows = np.sort(rng.choice(len(features), size=min(16, len(features)), replace=False))
    vocab_rows = np.sort(rng.choice(logits.shape[1], size=min(256, logits.shape[1]), replace=False))
    weights = dequantize(tensor.data[vocab_rows], tensor.tensor_type).astype(np.float32)
    expected = logits[np.ix_(hidden_rows, vocab_rows)].astype(np.float32)
    observed = features[hidden_rows].astype(np.float32) @ weights.T
    norm = float(np.linalg.norm(expected) * np.linalg.norm(observed))
    error = float(np.max(np.abs(expected - observed)))
    similarity = float(np.vdot(expected, observed) / norm) if norm > 0 else 0.0
    if not np.isfinite(error) or similarity < 0.95:
        raise ValueError(f"The captured activations do not reproduce the original head logits (cosine {similarity:.5f})")
    return {"cosine": similarity, "max_abs_logit_difference": error, "hidden_rows": len(hidden_rows),
            "vocab_rows": len(vocab_rows)}


def prepare_head(tensor, packed, row_ids, device, compute_dtype):
    vocab, hidden = len(packed), int(tensor.shape[0])
    baseline = torch.empty((vocab, hidden), device=device, dtype=compute_dtype)
    train_weights = np.empty((len(row_ids), hidden), dtype=np.float32)
    for start in range(0, vocab, 1024):
        end = min(start + 1024, vocab)
        original = np.ascontiguousarray(dequantize(tensor.data[start:end], tensor.tensor_type), dtype=np.float32)
        if not np.isfinite(original).all():
            raise ValueError(f"The source head contains nonfinite weights in rows {start}:{end}")
        quantized = quantize(original, Q8)
        packed[start:end] = quantized
        baseline[start:end] = to_device(dequantize(quantized, Q8), device, compute_dtype)
        lo, hi = np.searchsorted(row_ids, [start, end])
        if hi > lo:
            train_weights[lo:hi] = original[row_ids[lo:hi] - start]
    return baseline, to_device(train_weights, device, torch.float32)


def setup_statistics(features, logits, ids, control, row_ids, temperature, batch_size, device, compute_dtype):
    n, top_k = ids.shape
    fixed = np.empty((n, top_k + 2), dtype=np.float32)
    original = np.empty_like(fixed)
    selected = to_device(row_ids, device, torch.long)
    with torch.no_grad():
        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            targets = to_device(ids[lo:hi], device, torch.long)
            original_scores = to_device(logits[lo:hi], device, torch.float32) / temperature
            original_top = original_scores.gather(1, targets)
            original_lse = original_scores.logsumexp(1)
            original_scores.scatter_(1, targets, -torch.inf)
            original_tail = original_scores.logsumexp(1)
            original[lo:hi] = torch.cat([original_top, original_lse[:, None], original_tail[:, None]], 1).cpu().numpy()
            x = to_device(features[lo:hi], device, compute_dtype)
            scores = (x @ control.T).to(torch.float32) / temperature
            teacher_top = scores.gather(1, targets)
            scores[:, selected] = -torch.inf
            lse = scores.logsumexp(1)
            scores.scatter_(1, targets, -torch.inf)
            tail = scores.logsumexp(1)
            fixed[lo:hi] = torch.cat([teacher_top, lse[:, None], tail[:, None]], 1).cpu().numpy()
            if hi % (batch_size * 64) == 0:
                print(f"PTQ calibration statistics {hi}/{n}", flush=True)
    if np.isnan(fixed).any() or not np.isfinite(original).all():
        raise ValueError("The captured or reconstructed output head produced invalid logits")
    return fixed, original


def categorical_losses(top_logits, partition_log, tail_log, teacher):
    model_log_prob = torch.cat([top_logits, tail_log[:, None]], 1) - partition_log[:, None]
    entropy = torch.xlogy(teacher, teacher).sum(1)
    cross_entropy = -(torch.where(teacher > 0, teacher * model_log_prob, 0)).sum(1)
    return entropy + cross_entropy


def calculate_batch(indices, weight, features, probabilities, teacher_row, fixed, temperature, device, compute_dtype):
    x = to_device(features[indices], device, compute_dtype)
    scores = (x @ weight.to(compute_dtype).T).to(torch.float32) / temperature
    targets = to_device(teacher_row[indices], device, torch.long)
    fixed_scores = to_device(fixed[indices], device, torch.float32)
    teacher = to_device(probabilities[indices], device, torch.float32)
    top_scores = torch.where(targets >= 0, scores.gather(1, targets.clamp(min=0)), fixed_scores[:, :-2])
    log_partition = torch.logaddexp(scores.logsumexp(1), fixed_scores[:, -2])
    mask = torch.zeros((len(indices), scores.shape[1] + 1), device=device, dtype=torch.bool)
    mask.scatter_(1, targets.masked_fill(targets < 0, scores.shape[1]), True)
    train_tail = scores.masked_fill(mask[:, :-1], -torch.inf)
    # logsumexp on an all-negative-infinite row would have a nonfinite gradient.
    # Keep a detached negative floor in rows whose tail has no trainable class.
    inactive = mask[:, :-1].all(1)
    safe_tail = train_tail.masked_fill(inactive[:, None], 0)
    selected_tail = safe_tail.logsumexp(1).masked_fill(inactive, -torch.inf)
    tail = torch.logaddexp(selected_tail, fixed_scores[:, -1])
    return categorical_losses(top_scores, log_partition, tail, teacher)


def mean_loss(indices, batch_size, function):
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            loss = function(indices[start:start + batch_size])
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Encountered nonfinite validation loss")
            total += loss.sum().item()
    return total / len(indices)


def storage_plan(reader, head, packed_bytes):
    header = bytearray(reader.data[:reader.data_offset])
    alignment = int(reader.alignment)
    plan = []
    offset = 0
    for tensor in reader.tensors:
        field = tensor.field.parts
        is_head = tensor.name == head.name
        n_bytes = packed_bytes if is_head else tensor.n_bytes
        if is_head:
            write_scalar(header, reader, field[-2], Q8.value)
        write_scalar(header, reader, field[-1], offset)
        padding = (-n_bytes) % alignment
        plan.append((tensor, is_head, padding))
        offset += n_bytes + padding
    return header, plan, len(header) + offset


def write_scalar(header, reader, array, value):
    offset = array.ctypes.data - reader.data.ctypes.data
    encoded = np.asarray(value, dtype=array.dtype).tobytes()
    if offset < 0 or offset + len(encoded) > len(header):
        raise ValueError("A header update fell outside the original GGUF metadata")
    header[offset:offset + len(encoded)] = encoded


def peer_paths(source, reader):
    count_field = reader.fields.get("split.count")
    count = int(count_field.contents()) if count_field is not None else 1
    if count == 1:
        return []
    ending = f"-00001-of-{count:05d}.gguf"
    if count != 2 or not source.name.endswith(ending):
        raise ValueError("Expected either one GGUF or a two-shard checkpoint with its original split naming")
    peer = source.with_name(source.name[:-len(ending)] + f"-00002-of-{count:05d}.gguf").resolve(strict=True)
    table = GGUFReader(peer)
    if int(table.fields["split.no"].contents()) != 1 or int(table.fields["split.count"].contents()) != count:
        raise ValueError("Expected the original second split shard")
    if any(tensor.name == HEAD for tensor in table.tensors):
        raise ValueError("The output head is duplicated in the companion shard")
    return [peer]


def pack_model(source, target, header, plan, packed_path):
    buffer = memoryview(bytearray(COPY_CHUNK))
    digest = sha256()
    with source.open("rb", buffering=0) as original, packed_path.open("rb", buffering=0) as replacement, target.open("xb") as out:
        out.write(header)
        for tensor, is_head, padding in plan:
            reader = replacement if is_head else original
            reader.seek(0 if is_head else tensor.data_offset)
            count = packed_path.stat().st_size if is_head else tensor.n_bytes
            while count:
                block = buffer[:min(count, COPY_CHUNK)]
                got = reader.readinto(block)
                if not got:
                    raise OSError(f"Unexpected EOF in tensor {tensor.name}")
                if not is_head:
                    digest.update(block[:got])
                out.write(block[:got])
                count -= got
            out.write(bytes(padding))
    return digest.hexdigest()


def verify_model(target, source_reader, digest):
    reader = GGUFReader(target)
    before = [(tensor.name, tuple(tensor.shape)) for tensor in source_reader.tensors]
    after = [(tensor.name, tuple(tensor.shape)) for tensor in reader.tensors]
    if before != after:
        raise ValueError("Export changed tensor names or shapes")
    actual = sha256()
    for old, new in zip(source_reader.tensors, reader.tensors, strict=True):
        if new.name == HEAD:
            if new.tensor_type != Q8:
                raise ValueError("Exported output head is not Q8_0")
        else:
            if old.tensor_type != new.tensor_type or old.n_bytes != new.n_bytes:
                raise ValueError(f"Export changed storage type or size of {new.name}")
            actual.update(memoryview(new.data).cast("B"))
    if actual.hexdigest() != digest:
        raise ValueError("Export changed packed bytes outside the output head")


def run(args):
    source = args.model.resolve(strict=True)
    output = args.output_dir.absolute()
    if output.exists():
        raise FileExistsError(output)
    reader = GGUFReader(source)
    architecture = reader.fields.get("general.architecture")
    if architecture is None or architecture.contents() != "qwen4exp":
        raise ValueError("QAT output head requires a Qwen4Exp GGUF")
    peers = peer_paths(source, reader)
    head = next((tensor for tensor in reader.tensors if tensor.name == HEAD), None)
    if head is None or len(head.shape) != 2 or head.shape[0] % 32:
        raise ValueError("Expected a separate output.weight with a group-32-compatible hidden width")
    rows, ids, teacher, features, logits, temperature = read_captures(args.teacher, args.student)
    vocab, hidden = tuple(int(value) for value in head.shape[::-1])
    if logits.shape[1] != vocab or features.shape[1] != hidden:
        raise ValueError("The captured student dimensions do not match the candidate output head")
    runtime_parity = check_capture_head(head, features, logits, args.seed)
    print(f"Original head capture parity cosine {runtime_parity['cosine']:.6f}", flush=True)

    train, validation = partition(rows, args.seed, args.val_fraction)
    row_ids, special = selected_rows(reader, train, ids, teacher, vocab, args.train_rows, args.always_train_id)
    row_lookup = np.full(vocab, -1, dtype=np.int32)
    row_lookup[row_ids] = np.arange(len(row_ids), dtype=np.int32)
    teacher_row = row_lookup[ids]
    row_bytes = hidden // 32 * 34
    header, plan, main_size = storage_plan(reader, head, vocab * row_bytes)
    total_bytes = main_size + sum(peer.stat().st_size for peer in peers)
    if total_bytes >= EXCLUSIVE_BYTE_LIMIT:
        raise ValueError(f"Candidate needs {total_bytes:,} bytes including all shards, above the strict sub-1-BPW limit")

    device = torch.device(args.device)
    compute_dtype = torch.float16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as temp:
        work = Path(temp)
        candidate_dir = work / "candidate"
        candidate_dir.mkdir()
        q8_path = work / "head.q8_0"
        packed = np.memmap(q8_path, mode="w+", dtype=np.uint8, shape=(vocab, row_bytes))
        print(f"Preparing {vocab:,} native Q8_0 rows, {len(row_ids):,} trainable", flush=True)
        control, initial = prepare_head(head, packed, row_ids, device, compute_dtype)
        fixed, original = setup_statistics(features, logits, ids, control, row_ids, temperature,
                                           args.batch_size, device, compute_dtype)
        del control

        def head_losses(index, weights):
            return calculate_batch(index, weights, features, teacher, teacher_row, fixed, temperature,
                                   device, compute_dtype)

        def original_losses(index):
            logits_and_mass = to_device(original[index], device, torch.float32)
            target = to_device(teacher[index], device, torch.float32)
            return categorical_losses(logits_and_mass[:, :-2], logits_and_mass[:, -2], logits_and_mass[:, -1], target)

        # Read the PTQ control weights from the actual GGUF byte representation.
        ptq_weights = to_device(dequantize(np.asarray(packed[row_ids]), Q8), device, torch.float32)
        original_val = mean_loss(validation, args.batch_size, original_losses)
        ptq_val = mean_loss(validation, args.batch_size, lambda index: head_losses(index, ptq_weights))
        initial_delta = (fake_q8_0(initial) - ptq_weights).abs()
        fake_native_delta = initial_delta.max().item()
        fake_native_fraction = initial_delta.gt(1e-7).to(torch.float32).mean().item()
        del initial_delta
        if not np.isfinite(fake_native_delta) or (fake_native_delta > 1e-4 and fake_native_fraction > 1e-4):
            raise ValueError(f"Q8_0 fake quant disagreed with native PTQ on {fake_native_fraction:.4%} of weights")
        history = []
        master = torch.nn.Parameter(initial)
        if args.steps:
            rng = np.random.default_rng(args.seed)
            optimizer = torch.optim.AdamW([master], lr=args.lr, weight_decay=0)
            print(f"Training {args.steps} steps on {len(train):,} tokens. PTQ held-out KL {ptq_val:.6f}", flush=True)
            for step in range(1, args.steps + 1):
                optimizer.zero_grad(set_to_none=True)
                example = rng.choice(train, size=min(args.batch_size, len(train)), replace=False)
                forward_weight = fake_q8_0(master) if args.training_mode == "ste" else master
                loss = head_losses(example, forward_weight).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite QAT loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_([master], 1.0, error_if_nonfinite=True)
                optimizer.step()
                if step == 1 or step == args.steps or step % args.log_every == 0:
                    history.append({"step": step, "train_kl": loss.item()})
                    print(f"step {step}/{args.steps} train KL {loss.item():.6f}", flush=True)
            selected_values = np.ascontiguousarray(master.detach().cpu().numpy(), dtype=np.float32)
            packed[row_ids] = quantize(selected_values, Q8)
        packed.flush()

        exported_weights = to_device(dequantize(np.asarray(packed[row_ids]), Q8), device, torch.float32)
        exported_val = mean_loss(validation, args.batch_size, lambda index: head_losses(index, exported_weights))
        print(f"Held-out native-packed coarse KL: original={original_val:.6f}, PTQ={ptq_val:.6f}, export={exported_val:.6f}", flush=True)

        main = candidate_dir / source.name
        tensor_digest = pack_model(source, main, header, plan, q8_path)
        if main.stat().st_size != main_size:
            raise OSError("Exported candidate size differs from its GGUF offset plan")
        verify_model(main, reader, tensor_digest)
        for peer in peers:
            os.link(peer, candidate_dir / peer.name)
        evidence = {
            "method": ("Q8_0 head PTQ control" if not args.steps else
                       "Q8_0 head STE with teacher top-k plus tail KL" if args.training_mode == "ste" else
                       "Floating-point head KD followed by Q8_0 export"),
            "training_mode": args.training_mode,
            "source": str(source),
            "teacher_capture": str(args.teacher),
            "student_capture": str(args.student),
            "seed": args.seed,
            "temperature": temperature,
            "teacher_top_k": ids.shape[1],
            "steps": args.steps,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "train_rows": len(row_ids),
            "always_trained_token_ids": special,
            "train_row_ids_sha256": sha256(row_ids.astype("<i8").tobytes()).hexdigest(),
            "train_examples": len(train),
            "heldout_examples": len(validation),
            "heldout_sequence_ids": np.unique(rows[validation, 0]).tolist(),
            "heldout_kl_coarse_nats": {"original": original_val, "q8_0_ptq": ptq_val, "exported": exported_val},
            "original_head_capture_parity": runtime_parity,
            "fake_native_weight_max_delta": fake_native_delta,
            "fake_native_weight_difference_fraction": fake_native_fraction,
            "packed_non_head_sha256": tensor_digest,
            "source_head_type": head.tensor_type.name,
            "source_head_bytes": head.n_bytes,
            "exported_head_bytes": vocab * row_bytes,
            "checkpoint_bytes": total_bytes,
            "effective_bpw": 8 * total_bytes / ORIGINAL_TEXT_ELEMENTS,
            "training_log": history,
        }
        (candidate_dir / "qat.json").write_text(json.dumps(evidence, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        candidate_dir.rename(output)
    print(f"Wrote {output / source.name} ({total_bytes:,} bytes, {evidence['effective_bpw']:.6f} effective BPW)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int, help="Use 0 for the exact same native Q8_0 PTQ control")
    parser.add_argument("--training-mode", choices=("ste", "float"), default="ste",
                        help="Quantize trainable rows during training, or only during export")
    parser.add_argument("--train-rows", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--always-train-id", action="append", type=int, default=[])
    args = parser.parse_args()
    if args.steps < 0 or min(args.train_rows, args.batch_size, args.log_every) < 1 or not 0 < args.val_fraction < 1 or not args.lr > 0:
        parser.error("Check steps, row count, batch size, log interval, holdout fraction, and learning rate")
    run(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, FloatingPointError) as error:
        print(f"qat_head: {error}", file=sys.stderr)
        sys.exit(1)
