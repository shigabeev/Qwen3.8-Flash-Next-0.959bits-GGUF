#!/usr/bin/env python3
"""Grade fixed public benchmark generations. Executable answers run only in Bubblewrap."""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from gpqa import parse_answer
from make_tasks import HERE, HUMAN_DATA, load_data


NUMBER = r"[+-]?(?:[0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)"
GSM_MARKER = re.compile(r"####[ \t]*(" + NUMBER + ")")
GSM_NUMBERS = re.compile(NUMBER)
CODE_BLOCKS = re.compile(r"(?ms)^[ \t]*```(?:python3?|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*(?:\r?\n|$)", re.IGNORECASE)


def jsonl(paths):
    records = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = row["id"]
            if name in records:
                raise ValueError(f"Duplicate ID {name} in {path}")
            records[name] = row
    return records


def numeric(value):
    if value is None or len(value) > 64:
        return None
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None


def gsm_grade(task, response):
    target = numeric(task["answer"])
    if target is None:
        raise ValueError(f"Invalid GSM8K answer for {task['id']}")
    markers = GSM_MARKER.findall(response)
    marked = numeric(markers[-1]) if markers else None
    numbers = GSM_NUMBERS.findall(response)
    flexible = marked if marked is not None else (numeric(numbers[-1]) if numbers else None)
    return {
        "metrics": {"gsm8k": marked == target, "gsm8k_flexible": flexible == target},
        "expected": str(target), "marked": str(marked) if marked is not None else None,
        "flexible": str(flexible) if flexible is not None else None,
    }


def choice_grade(task, response):
    target = task["answer"].strip().upper()
    if target not in {"A", "B", "C", "D"}:
        raise ValueError(f"Invalid GPQA answer for {task['id']}")
    observed = parse_answer(response)
    return {"metrics": {"gpqa_diamond": observed == target}, "expected": target, "observed": observed}


def solution_source(response, entry_point):
    if len(response.encode()) > 32768 or "\0" in response:
        raise ValueError("Oversized or invalid completion")
    blocks = CODE_BLOCKS.findall(response)
    if not blocks and "```" not in response:
        blocks = [response]
    for source in blocks:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
            return source
    raise ValueError(f"No syntactically complete definition of {entry_point}")


def run_isolated(fixture, deps, python_args, timeout=130):
    command = [
        "bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
        "--new-session", "--clearenv",
    ]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/alternatives"):
        if Path(path).exists():
            command.extend(("--ro-bind", path, path))
    command.extend((
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp",
        "--ro-bind", str(fixture), "/work", "--ro-bind", str(deps), "/deps", "--chdir", "/work",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "PYTHONPATH", "/deps", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "PYTHONHASHSEED", "0",
        "--", "/usr/bin/prlimit", "--nproc=48:48", "--as=1073741824:1073741824", "--cpu=125:125",
        "--fsize=32768:32768", "--nofile=64:64", "--", "/usr/bin/python3", *python_args,
    ))
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            timeout=timeout, check=False,
        )
        stdout.seek(0)
        stderr.seek(0)
        return process.returncode, stdout.read().decode(errors="replace"), stderr.read().decode(errors="replace")


def human_grade(problem, response, deps):
    filename = HERE / "human_worker.py"
    try:
        code = solution_source(response, problem["entry_point"])
    except ValueError as err:
        return {"metrics": {"humaneval": False, "humanevalplus": False}, "error": str(err)}
    with tempfile.TemporaryDirectory(prefix="qwen-public-eval-") as path:
        fixture = Path(path)
        fixture.chmod(0o755)
        (fixture / "candidate.py").write_text(code, encoding="utf-8")
        (fixture / "problem.json").write_text(json.dumps(problem), encoding="utf-8")
        shutil.copyfile(filename, fixture / filename.name)
        try:
            status, stdout, stderr = run_isolated(fixture, deps, [filename.name])
        except subprocess.TimeoutExpired:
            return {"metrics": {"humaneval": False, "humanevalplus": False}, "error": "Overall wall timeout"}
    if status:
        raise RuntimeError(f"Isolated EvalPlus worker failed on {problem['task_id']}: {status} {stderr[-2000:]}")
    splits = json.loads(stdout)
    return {"metrics": {
        "humaneval": splits["base"]["pass"],
        "humanevalplus": splits["base"]["pass"] and splits["plus"]["pass"],
    }, "checks": splits}


def preflight(deps, problems):
    if not (deps / "evalplus/eval/__init__.py").is_file() or not shutil.which("bwrap"):
        raise RuntimeError("Full coding grading needs the archived EvalPlus modules and Linux Bubblewrap")
    problem = problems["HumanEval/0"]
    completion = problem["prompt"] + problem["canonical_solution"]
    result = human_grade(problem, completion, deps)
    if not result["metrics"]["humanevalplus"]:
        raise RuntimeError(f"Canonical solution failed evaluator preflight: {result}")
    print("EvalPlus preflight passed the canonical HumanEval/0 on base and plus checks.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", type=Path)
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--deps", type=Path, default=HERE / "grader-deps")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not all((args.tasks, args.responses, args.output)):
        parser.error("--tasks, --responses, and --output are required")
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be between 1 and 8")

    tasks = jsonl(args.tasks or [])
    responses = jsonl([args.responses]) if args.responses else {}
    if set(responses) - tasks.keys():
        raise ValueError("Response IDs do not match the frozen task manifest")
    if not args.preflight and not args.allow_partial and set(tasks) - responses.keys():
        raise ValueError(f"Missing {len(set(tasks) - responses.keys())} responses; use --allow-partial only for an interim score")
    deps = args.deps.resolve()
    problems = {}
    if args.preflight or any(tasks[name]["suite"] == "humanevalplus" for name in responses):
        problems = {row["task_id"]: row for row in load_data(args.data, HUMAN_DATA)}
        preflight(deps, problems)
    if args.preflight:
        return

    def grade(name):
        task = tasks[name]
        response = responses[name]
        suite = task["suite"]
        if response.get("suite", suite) != suite or not isinstance(response["response"], str):
            raise ValueError(f"Invalid response metadata for {name}")
        answer = response["response"]
        if suite == "gsm8k":
            result = gsm_grade(task, answer)
        elif suite == "gpqa_diamond":
            result = choice_grade(task, answer)
        elif suite == "humanevalplus":
            result = human_grade(problems[name], answer, deps)
        else:
            raise ValueError(f"Unknown benchmark {suite}")
        return {"id": name, "suite": suite, "finish_reason": response.get("finish_reason"), **result}

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(grade, (name for name in tasks if name in responses)))
    metrics = defaultdict(list)
    for row in results:
        for name, passed in row["metrics"].items():
            metrics[name].append(passed)
    summary = {key: {"passed": sum(vals), "n": len(vals), "accuracy": sum(vals) / len(vals)}
               for key, vals in metrics.items()}
    document = {
        "task_manifest_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in args.tasks},
        "responses_sha256": sha256(args.responses.read_bytes()).hexdigest(),
        "complete": len(responses) == len(tasks), "summary": summary, "tasks": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
