"""Grade already generated fixture answers in one verified namespace."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from eval import canonical, check_sandbox, invoke_sandbox, run_fixture, selected_tasks, summarize, write_report


def check_terminal_tools():
    check_sandbox("bwrap", "")
    with tempfile.TemporaryDirectory(prefix="subbit-tools-") as directory:
        root = Path(directory)
        root.chmod(0o755)
        command = ["/bin/bash", "-c", "type awk sed sort uniq grep cut head tail bash python3 jq"]
        code, _, stderr = invoke_sandbox("bwrap", "", root, command)
        if code:
            raise RuntimeError(f"Terminal tools unavailable in Bubblewrap: {stderr}")


def regrade(source, suite, tasks, baseline):
    report = json.loads(source.read_text())
    if not report["complete"]:
        raise ValueError(f"Cannot regrade incomplete results: {source}")
    settings = {**report["settings"], "sandbox": "bwrap", "image": None}
    fixtures = {task[0]: (category, task) for category, task in tasks}
    if list(fixtures) != settings["task_ids"] or list(fixtures) != [task["id"] for task in report["tasks"]]:
        raise ValueError(f"Task order changed for {source}")
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ("eval.py", "regrade_fixtures.py")}
    fingerprint = hashlib.sha256(canonical([hashes, settings, tasks])).hexdigest()
    if baseline and baseline["fingerprint"] != fingerprint:
        raise ValueError(f"Baseline uses a different {suite} task configuration")
    for result in report["tasks"]:
        category, task = fixtures[result["id"]]
        try:
            passed, details = run_fixture(category, task, result["response"], "bwrap", "")
        except (SyntaxError, ValueError, TimeoutError, subprocess.TimeoutExpired) as error:
            passed = False
            details = {"worker_error": type(error).__name__, "message": str(error)}
        result.update({"pass": passed, "details": details})
    report["summary"], report["quality_gate"] = summarize(report["tasks"], baseline, max_regressions=0)
    report.update(settings=settings, fingerprint=fingerprint, script_sha256=hashes["eval.py"],
                  regrader_sha256=hashes["regrade_fixtures.py"],
                  response_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, default=Path("results"), nargs="?")
    args = cli.parse_args()
    check_terminal_tools()
    target = args.results / "regraded"
    for suite in ("dev", "holdout"):
        tasks = selected_tasks(suite, 0)
        completed = {}
        candidates = []
        for source in sorted(args.results.glob(f"*/{suite}.json")):
            original = json.loads(source.read_text())
            if not original.get("complete"):
                continue
            if original["baseline"] is None:
                completed[original["variant"]] = regrade(source, suite, tasks, None)
            else:
                candidates.append((source, original))
        for source, original in candidates:
            completed[original["variant"]] = regrade(source, suite, tasks, completed[original["baseline"]])
        for name, report in completed.items():
            path = target / name / f"{suite}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_report(path, report)
            print(suite, name, json.dumps({"summary": report["summary"], "quality_gate": report["quality_gate"]}))


if __name__ == "__main__":
    main()
