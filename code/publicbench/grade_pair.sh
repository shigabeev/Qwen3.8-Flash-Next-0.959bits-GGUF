#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
suites=(gpqa-diamond humanevalplus gsm8k)
prompts=(gpqa_diamond.tasks.jsonl tasks-humanevalplus.jsonl tasks-gsm8k.jsonl)
runner=$(cat bench.pid)
ready() {
    local role=$1 i count
    for ((i=0; i<${#suites[@]}; i++)); do
        [[ -f "bench-$role/${suites[i]}.jsonl" ]] || return 1
        count=$(wc -l < "bench-$role/${suites[i]}.jsonl")
        [[ "$count" -eq "$(wc -l < "${prompts[i]}")" ]] || return 1
    done
}
for role in reference candidate; do
    dir="bench-$role"
    while ! ready "$role"; do
        state=$(ps -p "$runner" -o stat=) || state=
        if [[ -z "$state" || "$state" == Z* ]]; then
            echo "$role responses are incomplete and the generation runner exited" >&2
            exit 1
        fi
        sleep 6
    done
    cat "$dir/gpqa-diamond.jsonl" "$dir/humanevalplus.jsonl" "$dir/gsm8k.jsonl" > "$dir/responses.jsonl"
    if [[ ! -s "$dir/grades.json" ]]; then
        python3 -u grade.py --tasks "${prompts[@]}" --responses "$dir/responses.jsonl" --output "$dir/grades.json"
    fi
done
python3 paired.py bench-reference/grades.json bench-candidate/grades.json --output paired.json
