#!/usr/bin/env python3
"""Prepare and grade GPQA Diamond in a paired direct-answer evaluation.

All 198 questions and the first seed-0 choice permutation are from OpenAI
simple-evals. This run asks for a single answer line and grades one draw per
question. It uses a different prompting and sampling protocol from the
published simple-evals aggregate.
"""

import argparse
from collections.abc import Iterable
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import urllib.request


SUITE = "gpqa_diamond"
SOURCE = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
SOURCE_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
QUESTION_COUNT = 198
LETTERS = "ABCD"
ANSWER_COLUMNS = ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
SYSTEM = "Answer the multiple-choice question using the required answer format."
INSTRUCTION = "Choose the best option. Reply with one line in the form Answer: X, where X is A, B, C, or D."
ANSWER_PATTERN = re.compile(r"^[ \t]*Answer[ \t]*:[ \t]*([A-D])[ \t]*$", re.IGNORECASE | re.MULTILINE)


def read_source(path: Path | None) -> bytes:
    if path is None:
        with urllib.request.urlopen(SOURCE, timeout=60) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("GPQA Diamond source SHA-256 differs from the pinned release")
    return data


def prepare(data: bytes) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    randomizer = random.Random(0)
    tasks = []
    for index, row in enumerate(reader):
        choices = [row[column] for column in ANSWER_COLUMNS]
        permutation = randomizer.sample(range(4), 4)
        options = "\n".join(f"{letter}) {choices[choice]}" for letter, choice in zip(LETTERS, permutation))
        correct_text = row[ANSWER_COLUMNS[0]]
        displayed_choices = [choices[choice] for choice in permutation]
        answer = LETTERS[displayed_choices.index(correct_text)]
        tasks.append({
            "id": f"{SUITE}/{index:03d}",
            "suite": SUITE,
            "prompt": f"{INSTRUCTION}\n\n{row['Question']}\n\n{options}",
            "system": SYSTEM,
            "answer": answer,
        })
    if len(tasks) != QUESTION_COUNT:
        raise ValueError(f"Expected {QUESTION_COUNT} GPQA Diamond questions, found {len(tasks)}")
    return tasks


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def index_jsonl(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                item_id = row["id"]
                if not isinstance(item_id, str) or item_id in rows:
                    raise ValueError(f"Invalid or duplicate item ID {item_id!r} in {path}")
                rows[item_id] = row
    return rows


def parse_answer(response: str) -> str | None:
    match = ANSWER_PATTERN.search(response)
    return match.group(1).upper() if match else None


def grade(tasks_file: Path, reference_file: Path, candidate_file: Path) -> list[dict]:
    all_tasks = index_jsonl(tasks_file)
    tasks = {item_id: row for item_id, row in all_tasks.items() if row["suite"] == SUITE}
    if len(tasks) != QUESTION_COUNT:
        raise ValueError(f"Expected {QUESTION_COUNT} GPQA Diamond items, found {len(tasks)}")
    reference = index_jsonl(reference_file)
    candidate = index_jsonl(candidate_file)
    for name, rows in (("reference", reference), ("candidate", candidate)):
        missing = tasks.keys() - rows.keys()
        if missing:
            raise ValueError(f"{name} is missing {len(missing)} GPQA Diamond items")

    results = []
    for item_id, task in tasks.items():
        correct = task["answer"]
        if correct not in tuple(LETTERS):
            raise ValueError(f"Invalid expected answer for {item_id}")
        reference_answer = parse_answer(reference[item_id]["response"])
        candidate_answer = parse_answer(candidate[item_id]["response"])
        results.append({
            "id": item_id,
            "suite": SUITE,
            "answer": correct,
            "reference_answer": reference_answer,
            "reference_pass": reference_answer == correct,
            "candidate_answer": candidate_answer,
            "candidate_pass": candidate_answer == correct,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Write the 198 frozen benchmark prompts")
    preparation.add_argument("--output", type=Path, required=True)
    preparation.add_argument("--source", type=Path, help="Supply the pinned CSV from a local file")
    grading = commands.add_parser("grade", help="Write per-item paired scoring results for saved responses")
    grading.add_argument("--tasks", type=Path, required=True)
    grading.add_argument("--reference", type=Path, required=True)
    grading.add_argument("--candidate", type=Path, required=True)
    grading.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "prepare":
        tasks = prepare(read_source(args.source))
        write_jsonl(args.output, tasks)
        print(json.dumps({"suite": SUITE, "items": len(tasks), "source": SOURCE, "source_sha256": SOURCE_SHA256}))
        return

    results = grade(args.tasks, args.reference, args.candidate)
    write_jsonl(args.output, results)
    print(json.dumps({
        "suite": SUITE,
        "items": len(results),
        "reference_passed": sum(row["reference_pass"] for row in results),
        "candidate_passed": sum(row["candidate_pass"] for row in results),
        "lost": sum(row["reference_pass"] and not row["candidate_pass"] for row in results),
        "gained": sum(not row["reference_pass"] and row["candidate_pass"] for row in results),
        "reference_unparsed": sum(row["reference_answer"] is None for row in results),
        "candidate_unparsed": sum(row["candidate_answer"] is None for row in results),
    }))


if __name__ == "__main__":
    main()
