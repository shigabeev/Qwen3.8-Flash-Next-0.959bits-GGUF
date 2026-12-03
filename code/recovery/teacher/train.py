"""Distill a packed Flash-Next student's output projection into a small GGUF LoRA."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import tempfile

from gguf import GGUFReader, GGUFWriter
import numpy as np
import torch
import torch.nn.functional as F


PUBLIC_BUDGET = 22_117_987_440


@dataclass(frozen=True)
class Shape:
    rows: int
    vocabulary: int
    hidden: int
    top_k: int
    temperature: float
    student: int

    @classmethod
    def read(cls, directory):
        values = (directory / "shape.txt").read_text().split()
        return cls(*(int(item) for item in values[:4]), float(values[4]), int(values[5]))


def mmap(path, dtype, shape):
    size = np.dtype(dtype).itemsize * int(np.prod(shape))
    if size != path.stat().st_size:
        raise ValueError(f"Wrong capture size for {path}")
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


class CapturedPair:
    def __init__(self, teacher, student):
        left, right = Shape.read(teacher), Shape.read(student)
        if left.student != 0 or right.student != 1 or (
            left.rows, left.vocabulary, left.hidden, left.top_k, left.temperature
        ) != (right.rows, right.vocabulary, right.hidden, right.top_k, right.temperature):
            raise ValueError("Teacher and student captures have different dimensions or scoring protocols")
        self.shape = left
        n, v, d, k = left.rows, left.vocabulary, left.hidden, left.top_k
        self.locations = mmap(student / "rows.i32", "<i4", (n, 3))
        original = mmap(teacher / "rows.i32", "<i4", (n, 3))
        if not np.array_equal(self.locations, original):
            raise ValueError("Teacher and student do not contain identical scored token positions")
        self.hidden = mmap(student / "hidden.f16", "<f2", (n, d))
        self.logits = mmap(student / "logits.f16", "<f2", (n, v))
        self.teacher_token_ids = mmap(teacher / "teacher_ids.i32", "<i4", (n, k))
        self.teacher_prob = mmap(teacher / "teacher_prob.f32", "<f4", (n, k + 1))
        if n == 0 or k <= 0 or k >= v or not np.isfinite(self.teacher_prob).all():
            raise ValueError("Invalid teacher distributions")
        if np.any(self.teacher_prob < 0) or np.any(self.teacher_token_ids < 0) or np.any(self.teacher_token_ids >= v):
            raise ValueError("Invalid selected token IDs or probability")
        if not np.allclose(self.teacher_prob.sum(axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError("Teacher top-k and other-bucket probabilities must sum to one")
        _, first, inverse = np.unique(self.locations[:, 0], return_index=True, return_inverse=True)
        self.relative_positions = self.locations[:, 1] - self.locations[first[inverse], 1]

    def batch(self, ids, device, first_weight):
        tensors = (
            self.hidden[ids].astype(np.float32),
            self.logits[ids].astype(np.float32),
            self.teacher_token_ids[ids].astype(np.int64),
            self.teacher_prob[ids],
            self.locations[ids, 2].astype(np.int64),
            np.where(self.relative_positions[ids] < 4, first_weight, 1).astype(np.float32),
        )
        return [torch.from_numpy(array).to(device) for array in tensors]


def split_rows(dataset, holdout, seed):
    sequences = np.unique(dataset.locations[:, 0])
    if len(sequences) < 2 or not 0 < holdout < 1:
        raise ValueError("A validation split needs at least two complete sequences")
    n_valid = max(1, min(len(sequences) - 1, round(len(sequences) * holdout)))
    selected = np.random.default_rng(seed).permutation(sequences)[:n_valid]
    valid = np.isin(dataset.locations[:, 0], selected)
    return np.flatnonzero(~valid), np.flatnonzero(valid)


def distribution_metrics(logits, teacher_ids, teacher_prob, targets, temperature):
    scaled = logits / temperature
    student_normalizer = torch.logsumexp(scaled, dim=1, keepdim=True)
    selected = scaled.gather(1, teacher_ids) - student_normalizer
    other_logits = scaled.scatter(1, teacher_ids, -torch.inf)
    log_tail = torch.logsumexp(other_logits, dim=1, keepdim=True) - student_normalizer
    student_log_prob = torch.cat((selected, log_tail), dim=1)
    teacher_log_prob = teacher_prob.clamp_min(torch.finfo(torch.float32).tiny).log()
    kl = (teacher_prob * (teacher_log_prob - student_log_prob)).sum(dim=1)
    ce = F.cross_entropy(logits, targets, reduction="none")
    predicted = logits.argmax(dim=1)
    return kl, ce, predicted.eq(teacher_ids[:, 0]), predicted.eq(targets)


def fake_fp16(tensor):
    rounded = tensor.to(torch.float16).to(torch.float32)
    return tensor + (rounded - tensor).detach()


class OutputAdapter(torch.nn.Module):
    def __init__(self, hidden, vocab, rank):
        super().__init__()
        self.a = torch.nn.Parameter(torch.empty(rank, hidden))
        self.b = torch.nn.Parameter(torch.zeros(vocab, rank))
        torch.nn.init.kaiming_uniform_(self.a, a=5 ** 0.5)

    def forward(self, hidden):
        return F.linear(F.linear(hidden, fake_fp16(self.a)), fake_fp16(self.b))


@torch.no_grad()
def evaluate(dataset, rows, adapter, batch_size, device, first_weight):
    sums = np.zeros(4, dtype=np.float64)
    first = np.zeros(2, dtype=np.float64)
    n_first = 0
    for offset in range(0, len(rows), batch_size):
        b = rows[offset:offset + batch_size]
        hidden, original, tokens, probs, targets, weights = dataset.batch(b, device, first_weight)
        adjusted = original if adapter is None else original + adapter(hidden)
        metrics = distribution_metrics(adjusted, tokens, probs, targets, dataset.shape.temperature)
        sums += [tensor.sum().item() for tensor in metrics]
        start = dataset.relative_positions[b] == 0
        start_mask = torch.from_numpy(start).to(device)
        first += [tensor[start_mask].sum().item() for tensor in metrics[:2]]
        n_first += int(start.sum())
    return {
        "n": len(rows),
        "coarsened_kl_nats": float(sums[0] / len(rows)),
        "next_token_nll": float(sums[1] / len(rows)),
        "teacher_argmax_agreement": float(sums[2] / len(rows)),
        "next_token_accuracy": float(sums[3] / len(rows)),
        "first_target_n": n_first,
        "first_target_kl": float(first[0] / n_first) if n_first else None,
        "first_target_nll": float(first[1] / n_first) if n_first else None,
    }


def export_adapter(base, output, adapter, required, maximum_bytes):
    reader = GGUFReader(base)
    architecture = reader.fields["general.architecture"].contents()
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    name = "output.weight"
    if name not in tensors:
        name = "token_embd.weight"
    if name not in tensors:
        raise ValueError("Base GGUF has no named vocabulary projection for this adapter")
    a = adapter.a.detach().cpu().numpy().astype(np.float16)
    b = adapter.b.detach().cpu().numpy().astype(np.float16)
    if tuple(tensors[name].shape) != (a.shape[1], b.shape[0]) or b.shape[1] != a.shape[0]:
        raise ValueError(f"Output projection dimensions do not match the exported adapter targeting {name}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("FP16 export produced nonfinite tensor values")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix="kd-export-", dir=output.parent) as directory:
        candidate = Path(directory) / output.name
        writer = GGUFWriter(candidate, architecture)
        writer.add_string("general.type", "adapter")
        writer.add_string("adapter.type", "lora")
        writer.add_float32("adapter.lora.alpha", float(a.shape[0]))
        writer.add_tensor(f"{name}.lora_a", a)
        writer.add_tensor(f"{name}.lora_b", b)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        packaged = {base.resolve(), *(path.resolve() for path in required)}
        match = re.search(r"-00001-of-(\d{5})\.gguf$", base.name)
        if match:
            for number in range(2, int(match[1]) + 1):
                packaged.add(base.with_name(base.name.replace("-00001-of-", f"-{number:05d}-of-")).resolve())
        file_bytes = candidate.stat().st_size
        total = file_bytes + sum(path.stat().st_size for path in packaged)
        if total >= maximum_bytes:
            raise ValueError(f"Required packed model and adapter exceed the strict package budget: {total} bytes")
        probe = GGUFReader(candidate)
        if {t.name for t in probe.tensors} != {f"{name}.lora_a", f"{name}.lora_b"}:
            raise ValueError("Unexpected exported tensors")
        candidate.replace(output)
    return {"adapter_bytes": file_bytes, "total_package_bytes": total, "adapter_tensor_name": name}


def train(args):
    torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    dataset = CapturedPair(args.teacher, args.student)
    train_ids, valid_ids = split_rows(dataset, args.holdout, args.seed)
    adapter = OutputAdapter(dataset.shape.hidden, dataset.shape.vocabulary, args.rank).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    initial = evaluate(dataset, valid_ids, None, args.batch, device, args.first_weight)
    print(json.dumps({"heldout_base": initial}), flush=True)
    best = None
    snapshot = None
    objective = dataset.shape.temperature ** 2
    for step in range(1, args.steps + 1):
        rows = rng.choice(train_ids, min(args.batch, len(train_ids)), replace=False)
        hidden, logits, ids, probs, targets, weights = dataset.batch(rows, device, args.first_weight)
        logits = logits + adapter(hidden)
        kl, ce, _, _ = distribution_metrics(logits, ids, probs, targets, dataset.shape.temperature)
        loss = ((kl * objective + args.ce_weight * ce) * weights).sum() / weights.sum()
        if not torch.isfinite(loss):
            raise ValueError("Training produced an invalid objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            valid = evaluate(dataset, valid_ids, adapter, args.batch, device, args.first_weight)
            print(json.dumps({"step": step, "loss": loss.item(), "heldout": valid}), flush=True)
            score = objective * valid["coarsened_kl_nats"] + args.ce_weight * valid["next_token_nll"]
            if best is None or score < best["objective"]:
                best = {"step": step, "objective": score, **valid}
                snapshot = {key: value.detach().cpu().clone() for key, value in adapter.state_dict().items()}
    adapter.load_state_dict(snapshot)
    packaged = export_adapter(args.base, args.output, adapter, args.required, args.maximum_bytes)
    result = {
        "capture": vars(dataset.shape), "train_rows": len(train_ids), "holdout_rows": len(valid_ids),
        "holdout_base": initial, "holdout_best": best,
        "config": {key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items() if key != "required"},
        **packaged,
    }
    args.output.with_suffix(".metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(packaged), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "student", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--required", type=Path, nargs="*", default=[])
    parser.add_argument("--maximum-bytes", type=int, default=PUBLIC_BUDGET)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--ce-weight", type=float, default=0.3)
    parser.add_argument("--first-weight", type=float, default=3.0)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=217)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.steps, args.rank, args.batch, args.eval_every, args.maximum_bytes) < 1:
        parser.error("Positive steps, rank, batch, evaluation interval and budget are required")
    if min(args.learning_rate, args.first_weight) <= 0 or min(args.ce_weight, args.weight_decay) < 0:
        parser.error("Invalid learning rate or objective weight")
    train(args)


if __name__ == "__main__":
    main()
