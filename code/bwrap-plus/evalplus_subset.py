#!/usr/bin/env python3
"""Greedy HumanEval+ v0.1.10 coding holdout with external process sandbox.

Uses the exact released OriginFmt test code for an explicitly chosen subset.
This script reports subset pass@1. It does not claim a full HumanEval+ score.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from eval import (
    canonical, check_sandbox, extract_code, invoke_sandbox, sample, SEED, summarize,
    validate_pure_function, write_report,
)


DATA_FILE = "HumanEvalPlus-v0.1.10-OriginFmt.jsonl.gz"
DATA_SHA256 = "daa7661c8189924068069b0872a440b491edb60f8bdf431d5957adc88d18bae5"
DATA_SOURCE = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/"
    "HumanEvalPlus-OriginFmt.jsonl.gz"
)
# Pure functions only. The identifier order is frozen before the experiment.
TASK_IDS = [f"HumanEval/{number}" for number in (32, 40, 46, 70, 96, 119, 123, 154)]
# The published OriginFmt assertion for task 32 rejects even its known answer.
GRADED_TASK_IDS = TASK_IDS[1:]
SYSTEM = (
    "Implement the requested Python function. Return exactly one fenced python "
    "code block containing the complete function, any imports, and any pure helper "
    "functions you need. Do not print or read files, stdin, or environment values."
)
PASS = "subbit-evalplus-pass"


def load_tasks(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError(f"Dataset sha256 differs from the pinned release: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = {row["task_id"]: row for row in map(json.loads, stream)}
    return [rows[task] for task in TASK_IDS]


def grade(row, answer, sandbox, image):
    code = extract_code(answer, {"python", "py", ""})
    validate_pure_function(code, row["entry_point"])
    test = row["test"]
    runner = (
        f"from candidate import {row['entry_point']} as tested_function\n"
        f"{test}\n"
        f"check(tested_function)\n"
        f"print({PASS!r})\n"
    )
    with tempfile.TemporaryDirectory(prefix="subbit-evalplus-") as directory:
        fixture = Path(directory)
        fixture.chmod(0o755)
        (fixture / "candidate.py").write_text(code, encoding="utf-8")
        (fixture / "runner.py").write_text(runner, encoding="utf-8")
        status, stdout, stderr = invoke_sandbox(
            sandbox, image, fixture, ["python3", "runner.py"], timeout=15,
        )
    return status == 0 and stdout.strip() == PASS, {
        "returncode": status, "stdout": stdout, "stderr": stderr,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name(DATA_FILE))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--responses", type=Path, help="Regrade the exact recorded answers from a generation run")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--model", default="default")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--request-timeout", type=float, default=180)
    parser.add_argument("--sandbox", choices=("bwrap", "docker"), default="bwrap")
    parser.add_argument("--image", default="python:3.11-slim")
    parser.add_argument("--max-regressions", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or min(args.max_tokens, args.request_timeout) <= 0:
        parser.error("Invalid port, token cap, or request timeout")
    if args.max_regressions < 0:
        parser.error("Regression limit cannot be negative")
    if args.output.exists():
        raise FileExistsError(f"Report already exists: {args.output}")

    tasks = load_tasks(args.dataset)
    check_sandbox(args.sandbox, args.image)
    settings = {
        "suite": "humanevalplus-v0.1.10-subset",
        "dataset": DATA_SOURCE,
        "dataset_sha256": DATA_SHA256,
        "task_ids": TASK_IDS,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "seed": SEED,
        "thinking": False,
        "sandbox": args.sandbox,
        "image": args.image if args.sandbox == "docker" else None,
    }
    script_paths = [Path(__file__), Path(__file__).with_name("eval.py")]
    script_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in script_paths}
    previous = json.loads(args.responses.read_text()) if args.responses else None
    if previous:
        if not previous["complete"] or previous["settings"] != settings:
            raise ValueError("Recorded responses require a complete run with identical generation settings")
        if [row["id"] for row in previous["tasks"]] != TASK_IDS:
            raise ValueError("Recorded responses use a different task order")
    settings["graded_task_ids"] = GRADED_TASK_IDS
    fingerprint = hashlib.sha256(canonical([script_hashes, settings])).hexdigest()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline is not None and (not baseline["complete"] or baseline["fingerprint"] != fingerprint):
        raise ValueError("Baseline is incomplete or uses a different evaluator or sampling setup")
    report = {
        "variant": args.variant, "settings": settings, "fingerprint": fingerprint,
        "script_hashes": script_hashes, "baseline": baseline["variant"] if baseline else None,
        "complete": False, "tasks": [],
    }
    if previous:
        report["response_source_sha256"] = hashlib.sha256(args.responses.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_report(args.output, report)
    for index, row in enumerate(tasks):
        started = time.monotonic()
        task = row["task_id"]
        if task not in GRADED_TASK_IDS:
            continue
        try:
            if previous:
                recorded = previous["tasks"][index]
                response, finish, usage = recorded["response"], recorded["finish_reason"], recorded["usage"]
            else:
                response, finish, usage = sample(
                    args.port, args.model, SYSTEM, row["prompt"], args.max_tokens, args.request_timeout,
                )
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            report["request_error"] = {"task": task, "type": type(error).__name__, "message": str(error)}
            write_report(args.output, report)
            raise
        try:
            passed, details = grade(row, response, args.sandbox, args.image)
        except (SyntaxError, ValueError, TimeoutError, subprocess.TimeoutExpired) as error:
            passed = False
            details = {"worker_error": type(error).__name__, "message": str(error)}
        result = {
            "id": task, "category": "coding", "pass": passed, "response": response,
            "finish_reason": finish, "usage": usage, "details": details,
            "wall_seconds": time.monotonic() - started,
        }
        report["tasks"].append(result)
        write_report(args.output, report)
        print(f"{task}: {'PASS' if passed else 'FAIL'} ({result['wall_seconds']:.2f}s)", flush=True)
    report["summary"], report["quality_gate"] = summarize(report["tasks"], baseline, args.max_regressions)
    report["complete"] = True
    write_report(args.output, report)
    print(json.dumps({"summary": report["summary"], "quality_gate": report["quality_gate"]}), flush=True)


if __name__ == "__main__":
    main()
