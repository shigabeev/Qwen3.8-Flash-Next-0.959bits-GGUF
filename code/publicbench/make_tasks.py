#!/usr/bin/env python3
"""Build fixed paired-generation prompts from the released benchmark data."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
HUMAN_DATA = "HumanEvalPlus-v0.1.10.jsonl.gz"
GSM_DATA = "gsm8k-test.jsonl"
HUMAN_SOURCE = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
GSM_SOURCE = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
)
SOURCE_HASHES = {
    HUMAN_DATA: "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    GSM_DATA: "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
CODE_SYSTEM = (
    "You are a Python programming assistant. Implement the requested function to satisfy its "
    "docstring and examples. Return a single fenced python code block containing the entire "
    "function and any necessary imports and helpers. Do not include demo calls or input/output code."
)
GSM_SYSTEM = (
    "Solve the math word problem. Show your work briefly, then on the final line write "
    "#### followed by the final numeric answer only, with no units."
)
GSM_SEED = "gsm8k-sample-v1-217"


def load_data(directory, name):
    path = directory / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f"Dataset bytes differ from the pinned source: {path}")
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as file:
        return [json.loads(line) for line in file]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def human_tasks(directory):
    release = load_data(directory, HUMAN_DATA)
    if [row["task_id"] for row in release] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("Unexpected HumanEval+ task IDs")
    return [
        {
            "id": row["task_id"], "suite": "humanevalplus", "system": CODE_SYSTEM,
            "prompt": "Implement the function in this problem.\n\n" + row["prompt"].rstrip(),
            "entry_point": row["entry_point"], "max_tokens": 1024,
        }
        for row in release
    ]


def gsm_tasks(directory, count):
    release = load_data(directory, GSM_DATA)
    if len(release) != 1319:
        raise ValueError("Unexpected GSM8K test split length")
    if count == 0:
        indices = range(len(release))
    else:
        if not 1 <= count <= len(release):
            raise ValueError("Invalid GSM8K sample size")
        ranked = sorted(range(len(release)), key=lambda i: hashlib.sha256(f"{GSM_SEED}:{i}".encode()).digest())
        indices = sorted(ranked[:count])
    return [
        {
            "id": f"GSM8K/{i}", "suite": "gsm8k", "system": GSM_SYSTEM,
            "prompt": release[i]["question"], "answer": release[i]["answer"].rsplit("#### ", 1)[1],
            "max_tokens": 768,
        }
        for i in indices
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--gsm-count", type=int, default=256, help="Use 0 to keep all 1,319 test problems")
    args = parser.parse_args()
    for suite, rows in (("humanevalplus", human_tasks(args.data)), ("gsm8k", gsm_tasks(args.data, args.gsm_count))):
        path = args.output / f"tasks-{suite}.jsonl"
        write_jsonl(path, rows)
        print(f"{len(rows)} tasks in {path} (sha256 {hashlib.sha256(path.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()
