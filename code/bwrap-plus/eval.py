#!/usr/bin/env python3
"""Paired Python function and shell data-task evaluation for local LLMs.

Custom deterministic dev and holdout suites. Every candidate is executed inside
bubblewrap or Docker. Only the local OpenAI-compatible inference endpoint is used.
"""

import argparse
import ast
from collections import defaultdict
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid


SEED = 217
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_CODE_BYTES = 12 * 1024
MAX_OUTPUT_BYTES = 32 * 1024

DEV_CODING = [
    ("merge_intervals", "merge_intervals(intervals)",
     "Merge closed integer intervals that overlap or are adjacent. Return sorted [left, right] lists. Input intervals have left <= right.",
     [([[[8, 10], [1, 3], [4, 5], [2, 6]]], [[1, 6], [8, 10]]), ([[]], []),
      ([[[-3, -2], [-1, -1], [0, 1]]], [[-3, 1]]), ([[[1, 4], [2, 2], [5, 5]]], [[1, 5]])]),
    ("minimum_cover", "minimum_cover(text, required)",
     "Return the shortest substring of text containing every character of required with multiplicity. Break ties by earliest start. Return the empty string if no such substring exists, including empty required.",
     [(["ADOBECODEBANC", "ABC"], "BANC"), (["caaab", "aa"], "aa"), (["abc", "d"], ""),
      (["abaacbab", "bba"], "bab"), (["something", ""], ""), (["aba", "ba"], "ab")]),
    ("grid_break", "grid_break(grid)",
     "Return the minimum number of moves from top-left to bottom-right in a rectangular 0/1 grid, moving orthogonally. You may enter at most one 1-cell. Start/end are always 0. Return -1 if unreachable.",
     [([[[0, 1, 0], [1, 1, 0], [0, 0, 0]]], 4), ([[[0, 1, 1, 0]]], -1),
      ([[[0]]], 0), ([[[0, 0, 1], [1, 0, 1], [1, 1, 0]]], 4)]),
    ("rank_inventory", "rank_inventory(entries, k)",
     "Each [sku, delta] adjusts that SKU's stock from zero. Return up to k [sku, stock] lists for positive remaining stock, sorted by descending stock and then ascending SKU. k is nonnegative.",
     [([[["b", 3], ["a", 2], ["b", -1], ["c", -2], ["d", 5]], 3], [["d", 5], ["a", 2], ["b", 2]]),
      ([[["x", -1], ["x", 1]], 10], []), ([[["a", 5]], 0], []),
      ([[["v", 2], ["a", 1], ["v", -5], ["v", 7]], 1], [["v", 4]])]),
    ("schedule", "schedule(tasks, dependencies)",
     "Return the lexicographically smallest topological ordering of distinct string tasks. Each [a, b] requires a before b, duplicate edges have the same meaning. Return [] for a cycle.",
     [([["x", "a", "b", "z"], [["a", "x"], ["a", "x"], ["b", "x"]]], ["a", "b", "x", "z"]),
      ([["a", "b"], [["a", "b"], ["b", "a"]]], []),
      ([["beta", "alpha", "gamma"], [["gamma", "alpha"]]], ["beta", "gamma", "alpha"]),
      ([["a"], [["a", "a"]]], [])]),
    ("rolling_medians", "rolling_medians(values, width)",
     "For each full consecutive window of positive size width, return its median. For an even window return the arithmetic mean of the two middle numbers. No full window yields [].",
     [([[1, 8, -2, 7, 7], 3], [1, 7, 7]), ([[1, 4, 2, 8], 2], [2.5, 3, 5]),
      ([[], 1], []), ([[0, 0, -2], 1], [0, 0, -2]), ([[1], 2], [])]),
]

HOLDOUT_CODING = [
    ("allocate_rooms", "allocate_rooms(meetings)",
     "Return the minimum number of rooms for nonempty half-open integer intervals [start, end). Meetings ending at another's start can share a room.",
     [([[[0, 4], [4, 9], [2, 4], [3, 6]]], 3), ([[]], 0),
      ([[[0, 1], [0, 1], [1, 2], [1, 2]]], 2), ([[[0, 50], [2, 3], [4, 5], [6, 7]]], 2)]),
    ("longest_balanced", "longest_balanced(bits)",
     "Return the maximum length of a contiguous subarray of zeros and ones having the same number of zeros and ones. Return 0 if there is no nonempty such subarray.",
     [([[0, 1, 0, 0, 1, 1, 0]], 6), ([[1, 1, 1]], 0), ([[]], 0),
      ([[1, 0, 0, 0, 1, 1, 1, 1]], 6), ([[0, 1]], 2)]),
    ("apply_patch_ops", "apply_patch_ops(values, operations)",
     "Apply operations in order to a copy of values. [\"set\", i, x] replaces the element at i. [\"insert\", i, x] inserts x before i or appends at the current length. [\"delete\", i] removes i. Ignore out-of-range or negative indices. Return the final list.",
     [([[1, 2, 3], [["delete", 1], ["insert", 2, 8], ["set", 0, 9]]], [9, 3, 8]),
      ([[], [["insert", 0, 1], ["delete", -1], ["set", 1, 3]]], [1]),
      ([[3, 5], [["insert", 0, -1], ["delete", 0], ["delete", 1]]], [3]), ([[1], []], [1])]),
    ("candidate_groups", "candidate_groups(words)",
     "Group distinct original spellings that are anagrams after removing spaces and lowercasing. Return groups of at least two distinct originals. Sort strings within each group and sort groups lexicographically.",
     [([["Dormitory", "Dirty room", "abc", "bca", "abc", "xyz"]], [["Dirty room", "Dormitory"], ["abc", "bca"]]),
      ([["a", "a", "b"]], []), ([["a B", "B a", "AB", "a a"]], [["AB", "B a", "a B"]]),
      ([["ab", "ba", "ac", "ca"]], [["ab", "ba"], ["ac", "ca"]])]),
    ("route_count", "route_count(grid)",
     "Return the number of paths from top-left to bottom-right in a rectangular 0/1 grid by moving only down or right. Never visit a blocked 1-cell, including endpoints. Return 0 for an empty grid.",
     [([[[0, 0, 0], [0, 1, 0], [0, 0, 0]]], 2), ([[[1, 0]]], 0), ([[[0], [0], [0]]], 1),
      ([[]], 0), ([[[0, 0], [0, 1]]], 0), ([[[0, 0, 0], [0, 0, 0]]], 3)]),
    ("recover_order", "recover_order(events)",
     "Events are [time, name, value] triples. For each name return its latest value, with later input winning if times are equal. Output [name, value] pairs sorted by name.",
     [([[[3, "b", 5], [5, "a", 1], [4, "a", 0], [5, "a", 2]]], [["a", 2], ["b", 5]]),
      ([[]], []), ([[[-5, "a", 4], [-8, "a", 3]]], [["a", 4]]),
      ([[[9, "Z", 0], [10, "a", -3], [8, "Z", 4]]], [["Z", 0], ["a", -3]])]),
]

DEV_TERMINAL = [
    ("failed_jobs",
     "From jobs.tsv, print each distinct job ID with result FAIL and duration >= 15, one per line in ascending lexical order. The first line is a header.",
     {"jobs.tsv": "id\tresult\tduration\nb10\tFAIL\t15\na1\tPASS\t30\nc1\tFAIL\t4\nb10\tFAIL\t17\na9\tFAIL\t22\nq8\tFAIL\t100\n"},
     "a9\nb10\nq8"),
    ("tree_lines",
     "For every .txt file recursively below records, print <relative path from the current directory><TAB><line count>. Sort by relative path. Count all lines including blank ones.",
     {"records/a.txt": "a\n\n", "records/2024 april/two.txt": "a\nb\nc\n", "records/new/zero.txt": "",
      "records/new/skip.csv": "this must not be counted\n", "skip.txt": "also skip this\n"},
     "records/2024 april/two.txt\t3\nrecords/a.txt\t2\nrecords/new/zero.txt\t0"),
    ("csv_total",
     "Parse orders.csv as CSV with header sku,qty,price. For each SKU print SKU<TAB>sum(qty * price) sorted by SKU, using integer arithmetic. SKU text can contain commas.",
     {"orders.csv": 'sku,qty,price\n"bolt, short",2,3\nnut,9,1\n"bolt, short",3,5\nwasher,1,12\nnut,3,4\n'},
     "bolt, short\t21\nnut\t21\nwasher\t12"),
    ("join_price",
     "Join orders.tsv and stocks.tsv on SKU. Print SKU<TAB>quantity*price for each row of the orders file in that file's original order. Skip orders whose SKU is absent from stocks. Both have headers.",
     {"orders.tsv": "sku\tquantity\nbee\t3\ncat\t7\nbee\t2\naaa\t11\n",
      "stocks.tsv": "sku\tprice\naaa\t2\nbee\t6\ndog\t3\n"},
     "bee\t18\nbee\t12\naaa\t22"),
    ("group_jsonl",
     "Read events.jsonl as one JSON object per line. For records with ok=true, sum integer n by group, and print group<TAB>sum, sorted by group.",
     {"events.jsonl": '{"group":"z","n":3,"ok":true}\n{"group":"a","ok":false,"n":9}\n{"group":"a","ok":true,"n":2}\n{"group":"z","n":-5,"ok":true}\n'},
     "a\t2\nz\t-2"),
    ("column_diff",
     "Read previous.txt and current.txt as unordered item lists. Print each distinct current item absent from previous.txt, in ascending lexical order. Ignore empty lines.",
     {"previous.txt": "zip\napple\npear\n\n", "current.txt": "melon\npear\n\nbanana\nmelon\nzip\n"},
     "banana\nmelon"),
]

HOLDOUT_TERMINAL = [
    ("hourly_counts",
     "From readings.tsv with header hour,kind,value, count rows of kind rain per hour. Print hour<TAB>count ordered by increasing numeric hour. Omit hours with no rain rows.",
     {"readings.tsv": "hour\tkind\tvalue\n10\train\t15\n2\tsun\t300\n3\train\t1\n10\train\t2\n2\train\t4\n3\tsun\t100\n"},
     "2\t1\n3\t1\n10\t2"),
    ("newest_series",
     "Read snapshots.tsv, with header key,version,value. For each key, select the row with maximum integer version. Print key<TAB>value sorted by key.",
     {"snapshots.tsv": "key\tversion\tvalue\nax\t9\told\nba\t2\tfirst\nax\t11\tfresh\nax\t8\tearlier\nba\t22\tlast\n"},
     "ax\tfresh\nba\tlast"),
    ("json_names",
     "Read users.json as a JSON list. Print one name per line for records with active=true and at least two tags. Sort names lexically. A missing tags field represents an empty list.",
     {"users.json": '[{"name":"Zed","active":true,"tags":["x","y"]},{"name":"Ada K","active":true,"tags":["x","z"]},{"name":"Bee","active":false,"tags":["a","b"]},{"name":"Lin","active":true}]\n'},
     "Ada K\nZed"),
    ("compare_sources",
     "Read east.tsv and west.tsv. Each has the header sku,qty and can have repeated SKU rows. For SKUs present in both files print sku<TAB>(total east qty minus total west qty), sorted by SKU.",
     {"east.tsv": "sku\tqty\nk1\t5\nk2\t3\nk1\t4\nk3\t20\n",
      "west.tsv": "sku\tqty\nk2\t7\nk1\t3\nk1\t1\nk4\t99\n"},
     "k1\t5\nk2\t-4"),
    ("longest_file_names",
     "Recursively inspect entries under notes. For each .md file with at least three lines print its path relative to the current directory, sorted lexically. Ignore all non-.md files.",
     {"notes/x.md": "a\n\n\n", "notes/a details/y.md": "1\n2\n3\n4\n", "notes/a.md": "",
      "notes/ignore.txt": "1\n2\n3\n4\n", "notes/too short.md": "1\n2\n"},
     "notes/a details/y.md\nnotes/x.md"),
    ("quoted_csv",
     "Read products.csv with header name,quantity,state. Print name<TAB>quantity for rows in state open having integer quantity >= 10. Sort by ascending name. CSV names may contain a comma or a double quote.",
     {"products.csv": 'name,quantity,state\n"blue, large",15,open\n"wrench ""A""",22,open\nsmall,9,open\none,100,closed\nplain,10,open\n'},
     'blue, large\t15\nplain\t10\nwrench "A"\t22'),
]

CODING_SYSTEM = (
    "Solve the requested pure Python 3 function. Return exactly one fenced python code block. "
    "Do not read files, stdin, environment variables, or print anything. Return JSON-compatible values. "
    "You may import common Python algorithm modules."
)
TERMINAL_SYSTEM = (
    "Solve a local data-processing task. Return exactly one fenced bash code block. "
    "The script runs in a read-only directory containing the named input files, with bash, coreutils and Python 3, but no network. "
    "Print only the requested data to standard output. Do not modify any file."
)
PYTHON_RUNNER = """import json
import sys
import candidate

function = getattr(candidate, sys.argv[1])
cases = json.load(sys.stdin)
values = [function(*args) for args in cases]
json.dump(values, sys.stdout, allow_nan=False)
"""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def sample(port, model, system, prompt, max_tokens, timeout):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.0,
            "seed": SEED,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with LOCAL_HTTP.open(request, timeout=timeout) as reply:
        raw = reply.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("Response exceeded byte limit")
    answer = json.loads(raw)
    choice = answer["choices"][0]
    content = choice["message"].get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Non-text response content")
    return content, choice.get("finish_reason"), answer.get("usage", {})


def extract_code(content, languages):
    # The API's separate reasoning_content field is deliberately never read.
    blocks = re.findall(r"(?m)^\s*```([A-Za-z0-9_+-]*)[^\S\n]*\n(.*?)^\s*```\s*$", content, re.DOTALL)
    if blocks:
        if len(blocks) != 1 or blocks[0][0].lower() not in languages:
            raise ValueError("Expected one code block in the requested language")
        code = blocks[0][1]
    elif "```" in content:
        raise ValueError("Unterminated or invalid code block")
    else:
        code = content
    if not code.strip() or len(code.encode()) > MAX_CODE_BYTES or "\0" in code:
        raise ValueError("Missing, oversized, or invalid code")
    return code


def validate_pure_function(code, name):
    tree = ast.parse(code)
    modules = {
        "bisect", "collections", "functools", "heapq", "itertools", "math", "operator",
        "re", "statistics", "string", "typing",
    }
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        raise ValueError(f"Missing {name} function")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(item.name not in modules for item in node.names):
            raise ValueError("Unexpected module import")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in modules):
            raise ValueError("Unexpected module import")
        if isinstance(node, ast.Name) and (node.id.startswith("__") or node.id in {
            "breakpoint", "compile", "delattr", "eval", "exec", "getattr", "globals",
            "input", "locals", "open", "print", "setattr", "vars",
        }):
            raise ValueError("Unexpected name in pure function")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Unexpected private attribute")


def setup_limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    memory = 1024 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))


def sandbox_command(sandbox, image, fixture, arguments):
    if sandbox == "docker":
        name = f"subbit-eval-{uuid.uuid4().hex}"
        command = [
            "docker", "run", "--interactive", "--rm", "--pull=never", "--name", name,
            "--network=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=32",
            "--memory=128m", "--memory-swap=128m", "--cpus=1", "--user=65534:65534",
            "--log-driver=none", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=8m",
            "--mount", f"type=bind,source={fixture},target=/work,readonly", "--workdir=/work",
            "--env=LC_ALL=C.UTF-8", "--env=PYTHONDONTWRITEBYTECODE=1",
            image, *arguments,
        ]
        return command, name
    command = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--clearenv"]
    for directory in ("/usr", "/bin", "/lib", "/lib64"):
        if Path(directory).exists():
            command += ["--ro-bind", directory, directory]
    if Path("/etc/ld.so.cache").is_file():
        command += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    if Path("/etc/alternatives").is_dir():
        command += ["--ro-bind", "/etc/alternatives", "/etc/alternatives"]
    command += [
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(fixture), "/work", "--chdir", "/work",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LC_ALL", "C.UTF-8",
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--", "/usr/bin/prlimit", "--nproc=48:48", "--", *arguments,
    ]
    return command, None


def invoke_sandbox(sandbox, image, fixture, arguments, stdin=b"", timeout=12):
    command, docker_name = sandbox_command(sandbox, image, fixture, arguments)
    with tempfile.TemporaryFile() as input_file:
        input_file.write(stdin)
        input_file.seek(0)
        proc = subprocess.Popen(
            command, stdin=input_file, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, preexec_fn=setup_limits if sandbox == "bwrap" else None,
        )
        buffers = {"stdout": bytearray(), "stderr": bytearray()}
        deadline = time.monotonic() + timeout
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
                selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Sandbox wall timeout")
                    for key, _ in selector.select(remaining):
                        chunk = os.read(key.fileobj.fileno(), 4096)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        buffers[key.data].extend(chunk)
                        if len(buffers[key.data]) > MAX_OUTPUT_BYTES:
                            raise ValueError("Sandbox output limit exceeded")
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
                if docker_name is not None:
                    subprocess.run(["docker", "rm", "-f", docker_name], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=8, check=False)
            proc.stdout.close()
            proc.stderr.close()
    return proc.returncode, *(value.decode("utf-8", errors="replace") for value in buffers.values())


def run_fixture(category, task, content, sandbox, image):
    with tempfile.TemporaryDirectory(prefix="subbit-eval-") as directory:
        root = Path(directory)
        root.chmod(0o755)
        if category == "coding":
            name, _, _, cases = task
            source = extract_code(content, {"python", "py", ""})
            validate_pure_function(source, name)
            (root / "candidate.py").write_text(source, encoding="utf-8")
            (root / "runner.py").write_text(PYTHON_RUNNER, encoding="utf-8")
            inputs = json.dumps([args for args, _ in cases]).encode()
            code, stdout, stderr = invoke_sandbox(
                sandbox, image, root, ["python3", "runner.py", name], inputs,
            )
            expected = [result for _, result in cases]
            if code == 0:
                try:
                    observed = json.loads(stdout)
                except json.JSONDecodeError:
                    observed = None
                correct = isinstance(observed, list) and len(observed) == len(expected)
                matched = [a == b for a, b in zip(observed, expected)] if correct else []
                return all(matched) and correct, {"case_count": len(expected), "cases_passed": sum(matched),
                                                   "observed": observed, "stderr": stderr}
        else:
            _, _, files, expected = task
            for name, payload in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(payload, encoding="utf-8")
            source = extract_code(content, {"bash", "sh", "shell", ""})
            (root / "candidate.sh").write_text("set -euo pipefail\n" + source, encoding="utf-8")
            code, stdout, stderr = invoke_sandbox(sandbox, image, root, ["/bin/bash", "candidate.sh"])
            if code == 0:
                normalized = stdout.replace("\r\n", "\n").rstrip("\n")
                return normalized == expected, {"observed": normalized, "stderr": stderr}
        return False, {"returncode": code, "stdout": stdout, "stderr": stderr}


def check_sandbox(sandbox, image):
    if shutil.which(sandbox) is None:
        raise RuntimeError(f"Sandbox binary is unavailable: {sandbox}")
    with tempfile.TemporaryDirectory(prefix="subbit-sandbox-check-") as directory:
        fixture = Path(directory)
        fixture.chmod(0o755)
        (fixture / "sentinel").write_text("expected\n")
        command = [
            "/bin/bash", "-c",
            'set -eu; test "$(cat /work/sentinel)" = expected; test ! -e /work/.git; '
            '! (touch /work/write-test) >/dev/null 2>&1; '
            'python3 -c "import sys; print(int(sys.stdin.read()))"',
        ]
        code, stdout, stderr = invoke_sandbox(sandbox, image, fixture, command, stdin=b"37\n", timeout=25)
        if code or stdout.strip() != "37":
            raise RuntimeError(f"Sandbox preflight failed ({code}): {stderr[:2000]}")
    print(f"Sandbox preflight passed: {sandbox}", flush=True)


def selected_tasks(suite, limit):
    groups = (
        (("coding", DEV_CODING), ("terminal", DEV_TERMINAL)) if suite == "dev"
        else (("coding", HOLDOUT_CODING), ("terminal", HOLDOUT_TERMINAL))
    )
    return [(kind, task) for kind, tasks in groups for task in tasks[:limit or len(tasks)]]


def summarize(tasks, baseline, max_regressions):
    groups = defaultdict(list)
    for task in tasks:
        groups[task["category"]].append(task)
    summary = {}
    for category, group in groups.items():
        passed = sum(task["pass"] for task in group)
        summary[category] = {"n": len(group), "passed": passed, "accuracy": passed / len(group)}
    if baseline is None:
        return summary, None
    old = {task["id"]: task for task in baseline["tasks"]}
    regressions = [task["id"] for task in tasks if old[task["id"]]["pass"] and not task["pass"]]
    improvements = [task["id"] for task in tasks if task["pass"] and not old[task["id"]]["pass"]]
    for report in summary.values():
        report["paired_baseline"] = True
    return summary, {"passed": len(regressions) <= max_regressions,
                     "max_regressions": max_regressions,
                     "regressions": regressions, "improvements": improvements}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def write_report(path, report):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8080)
    cli.add_argument("--model", default="default", help="Model alias accepted by the local inference endpoint")
    cli.add_argument("--variant", help="Descriptive identifier of the tested checkpoint")
    cli.add_argument("--suite", choices=["dev", "holdout"], default="dev")
    cli.add_argument("--limit", type=int, default=0, help="Optional cap per category (0 selects all)")
    cli.add_argument("--max-tokens", type=int, default=768)
    cli.add_argument("--request-timeout", type=float, default=180)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--max-regressions", type=int, default=0)
    cli.add_argument("--sandbox", choices=["bwrap", "docker"], default="bwrap")
    cli.add_argument("--image", default="python:3.11-slim", help="Pre-existing local image used with --sandbox docker")
    cli.add_argument("--check-sandbox", action="store_true")
    args = cli.parse_args()
    if not 1 <= args.port <= 65535 or args.limit < 0 or args.max_regressions < 0 or args.max_tokens < 1:
        cli.error("Invalid port, token cap, regression threshold, or task limit")
    if not args.check_sandbox and not args.output:
        cli.error("--output is required for evaluation")
    return args


def main():
    args = parse_args()
    check_sandbox(args.sandbox, args.image)
    if args.check_sandbox:
        return
    if args.output.exists():
        raise FileExistsError(f"Report already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = selected_tasks(args.suite, args.limit)
    settings = {"suite": args.suite, "max_tokens": args.max_tokens, "temperature": 0, "seed": SEED,
                "thinking": False, "sandbox": args.sandbox,
                "image": args.image if args.sandbox == "docker" else None,
                "task_ids": [task[0] for _, task in tasks]}
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(canonical([script_sha256, settings, tasks])).hexdigest()
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline and (not baseline["complete"] or baseline["fingerprint"] != fingerprint):
        raise ValueError("Baseline report is incomplete or uses a different task selection or settings")
    report = {"variant": args.variant or args.model, "model_alias": args.model, "settings": settings,
              "fingerprint": fingerprint, "script_sha256": script_sha256,
              "baseline": baseline["variant"] if baseline else None,
              "complete": False, "tasks": []}
    write_report(args.output, report)

    for category, task in tasks:
        name = task[0]
        system = CODING_SYSTEM if category == "coding" else TERMINAL_SYSTEM
        prompt = f"Implement {task[1]}.\n\n{task[2]}" if category == "coding" else task[1]
        start = time.monotonic()
        try:
            content, finish_reason, usage = sample(
                args.port, args.model, system, prompt, args.max_tokens, args.request_timeout,
            )
        except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as error:
            report["request_error"] = {"task": name, "type": type(error).__name__, "message": str(error)}
            write_report(args.output, report)
            raise
        try:
            passed, details = run_fixture(category, task, content, args.sandbox, args.image)
        except (SyntaxError, ValueError, TimeoutError, subprocess.TimeoutExpired) as error:
            passed = False
            details = {"worker_error": type(error).__name__, "message": str(error)}
        task_result = {"id": name, "category": category, "pass": passed, "finish_reason": finish_reason,
                       "wall_seconds": time.monotonic() - start, "usage": usage,
                       "response": content, "details": details}
        report["tasks"].append(task_result)
        write_report(args.output, report)
        print(f"{category} {name}: {'PASS' if passed else 'FAIL'} ({task_result['wall_seconds']:.2f}s)", flush=True)
    report["summary"], report["quality_gate"] = summarize(report["tasks"], baseline, args.max_regressions)
    report["complete"] = True
    write_report(args.output, report)
    print(json.dumps({"summary": report["summary"], "quality_gate": report["quality_gate"]}), flush=True)


if __name__ == "__main__":
    main()
