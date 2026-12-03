#!/usr/bin/env bash
# Regrade the exact saved completions using Bubblewrap and the pinned evaluator.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${PYTHON_BIN:-/usr/bin/python3}"
run="recovery/runs/reap16-4head-recovery/full"
result=$(mktemp -d "${TMPDIR:-/tmp}/flash-next-replay.XXXXXXXX")
"$python_bin" publicbench/grade.py \
    --tasks publicbench/tasks-humanevalplus.jsonl publicbench/tasks-gsm8k.jsonl publicbench/gpqa_diamond.tasks.jsonl \
    --responses "$run/responses.jsonl" --output "$result/grades.json"
"$python_bin" - "$run" "$result" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("recovery").resolve()))
from benchmark import compare

run, output = map(Path, sys.argv[1:])
recorded = json.loads((run / "grades.json").read_text())
replay = json.loads((output / "grades.json").read_text())
for key in ("complete", "responses_sha256", "task_manifest_sha256", "summary"):
    if recorded[key] != replay[key]:
        raise ValueError(f"Replay differed for {key}")
old = {row["id"]: row["metrics"] for row in recorded["tasks"]}
new = {row["id"]: row["metrics"] for row in replay["tasks"]}
if old != new:
    raise ValueError("Item-level score replay mismatch")
compare(output, replay, "full")
if json.loads((run / "paired.json").read_text()) != json.loads((output / "paired.json").read_text()):
    raise ValueError("Paired outcome replay mismatch")
print("Verified every item and all paired statistics against the recorded run.")
PY
"$python_bin" recovery/report.py --raw recovery --output "$result/report.md"
cmp "$result/report.md" recovery/flash-next-subbit-recovery-report.md
printf 'Verified report and replay outputs in %s\n' "$result"
