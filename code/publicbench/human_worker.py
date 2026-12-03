#!/usr/bin/env python3
"""Run the official EvalPlus base and plus checks inside an isolated worker."""

import json
import multiprocessing
import os
from pathlib import Path

from evalplus.eval import PASS, untrusted_check
from evalplus.gen.util import trusted_exec


def main():
    multiprocessing.set_start_method("fork")
    os.environ["EVALPLUS_MAX_MEMORY_BYTES"] = str(1024 * 1024 * 1024)
    problem = json.loads(Path("problem.json").read_text(encoding="utf-8"))
    candidate = Path("candidate.py").read_text(encoding="utf-8")
    canonical = problem["prompt"] + problem["canonical_solution"]
    entry = problem["entry_point"]
    results = {}
    for split in ("base", "plus"):
        inputs = problem[f"{split}_input"]
        expected, reference_times = trusted_exec(canonical, inputs, entry, record_time=True)
        status, checks = untrusted_check(
            "humaneval", candidate, inputs, entry, expected,
            atol=problem["atol"], ref_time=reference_times, fast_check=True,
        )
        results[split] = {
            "status": status, "pass": status == PASS,
            "tested": len(checks), "total": len(inputs),
        }
        if status != PASS and checks:
            results[split]["first_failure"] = len(checks) - 1
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
