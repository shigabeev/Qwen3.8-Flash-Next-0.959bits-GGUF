#!/usr/bin/env python3
"""Make benchmark-disjoint PLE token coverage data from math training and Python source."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sysconfig

from gguf import GGUFReader

from prune import field_value


def digest(text):
    return hashlib.sha256(text).digest()


def collect_math(path):
    for index, line in enumerate(path.read_text().splitlines()):
        row = json.loads(line)
        if not isinstance(row.get("question"), str) or not isinstance(row.get("answer"), str):
            raise ValueError(f"Invalid GSM8K training row {index}")
        text = ("<|im_start|>user\n" + row["question"] + "<|im_end|>\n<|im_start|>assistant\n" + row["answer"])
        yield index, text


def collect_code(directory):
    for path in sorted(directory.glob("*.py")):
        relative = path.relative_to(directory).as_posix()
        if relative.startswith(("test", "_test", "__")):
            continue
        source = path.read_text(encoding="utf-8")
        if 1000 <= len(source) <= 300000:
            yield relative, f"# Python standard library source: {relative}\n\n" + source[:16000]


def split_domains(math, code, limit):
    sections = []
    for domain, records, maximum in (("math", math, limit), ("code", code, 100)):
        ranked = sorted(records, key=lambda record: digest(f"{domain}:{record[0]}".encode()))[:maximum]
        if len(ranked) < 10:
            raise ValueError(f"Insufficient {domain} records for a held-out split")
        cut = max(1, len(ranked) // 10)
        sections.append((domain, ranked[cut:], ranked[:cut]))
    return sections


def combine(sections, index, eos, seed):
    samples, manifest = [], {}
    for domain, *splits in sections:
        selected = splits[index]
        manifest[domain] = [key for key, _ in selected]
        samples.extend(text.removesuffix(eos) for _, text in selected)
    rng = random.Random(seed)
    rng.shuffle(samples)
    return eos.join(samples), manifest


def tokenize(tokenizer, model, text_path, token_path, log_path):
    with token_path.open("x") as destination, log_path.open("x") as log:
        subprocess.run([str(tokenizer), "-m", str(model), "-f", str(text_path), "--ids", "--no-bos", "--no-escape"],
                       stdout=destination, stderr=log, check=True, timeout=300)
    return json.loads(token_path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm-train", type=Path, required=True, help="Original GSM8K train.jsonl (7,473 rows).")
    parser.add_argument("--stdlib", type=Path, default=Path(sysconfig.get_path("stdlib")))
    parser.add_argument("--model", type=Path, required=True, help="GGUF for the teacher's tokenizer.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to llama-tokenize.")
    parser.add_argument("--math-items", type=int, default=2600)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = args.gsm_train.read_bytes()
    if len(raw.splitlines()) != 7473:
        raise ValueError("Use the 7,473 problem GSM8K training split. Benchmark test inputs are excluded.")
    reader = GGUFReader(args.model)
    eos_id = int(field_value(reader, "qwen4exp.ple.eos_token_id"))
    vocabulary = reader.fields["tokenizer.ggml.tokens"]
    eos = vocabulary.parts[vocabulary.data[eos_id]].tobytes().decode("utf-8")
    if not eos:
        raise ValueError("The PLE EOS token has no lexical representation")
    sections = split_domains(collect_math(args.gsm_train), collect_code(args.stdlib), args.math_items)

    args.output_dir.mkdir(parents=True)
    manifest = {"gsm_train_sha256": hashlib.sha256(raw).hexdigest(), "math_total": args.math_items,
                "ple_eos_id": eos_id, "ple_eos_token": eos, "splits": {}}
    for index, split in enumerate(("train", "holdout")):
        text, ids = combine(sections, index, eos, 217 + index)
        path = args.output_dir / f"{split}.txt"
        path.write_text(text)
        tokens = tokenize(args.tokenizer.resolve(), args.model, path, args.output_dir / f"{split}-ids.json",
                          args.output_dir / f"{split}-tokenize.log")
        boundaries = len(ids["code"]) + len(ids["math"]) - 1
        if tokens.count(eos_id) < boundaries:
            raise ValueError(f"Tokenizer did not retain the EOS separator in {split}")
        manifest["splits"][split] = {"tokens": len(tokens), "documents": ids,
                                    "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print({split: row["tokens"] for split, row in manifest["splits"].items()})


if __name__ == "__main__":
    main()
