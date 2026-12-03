#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p deployment-sanity
python3 - <<'PY'
from hashlib import sha256
import json
from pathlib import Path
subsets = []
for source in ('tasks-humanevalplus.jsonl', 'tasks-gsm8k.jsonl'):
    rows = [json.loads(line) for line in Path(source).read_text().splitlines()]
    selected = sorted(rows, key=lambda row: sha256(('deployed-sanity-v1:' + row['id']).encode()).digest())[:12]
    subsets.extend(sorted(selected, key=lambda row: row['id']))
Path('deployment-sanity/tasks.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in subsets))
PY
api=http://127.0.0.1:18085
current=
unload() {
    if [[ -n "$current" ]]; then
        curl --noproxy '*' -fsS --max-time 40 -H 'Content-Type: application/json' \
            -d "{\"model\":\"$current\"}" "$api/models/unload" >/dev/null || true
        current=
    fi
}
trap unload EXIT
trap 'exit 143' TERM
curl --noproxy '*' -fsS --max-time 8 "$api/v1/models" |
  jq -e '.data | all(.[]; .status.value == "sleeping" or .status.value == "unloaded")' >/dev/null
for role in reference candidate; do
    if [[ "$role" == reference ]]; then current=sc117-iq2-xs; else current=flash-next-subbit; fi
    python3 -u generate.py --port 18085 --model "$current" --workers 1 \
        --tasks deployment-sanity/tasks.jsonl --output "deployment-sanity/$role.jsonl"
    unload
    python3 -u grade.py --tasks deployment-sanity/tasks.jsonl --responses "deployment-sanity/$role.jsonl" \
        --output "deployment-sanity/$role.grades.json"
done
python3 -u paired.py deployment-sanity/reference.grades.json deployment-sanity/candidate.grades.json \
    --output deployment-sanity/paired.json
