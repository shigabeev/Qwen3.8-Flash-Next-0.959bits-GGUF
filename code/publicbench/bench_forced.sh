#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=gpqa-forced
mkdir -p "$root"
server=
cleanup() {
    if [[ -n "$server" ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; server=; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
tasks=gpqa_diamond.tasks.jsonl

for role in reference candidate; do
    destination="$root/$role"
    mkdir -p "$destination"
    mapfile -t args < "bench-$role/engine-argv.txt"
    port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
    for ((i=0; i<${#args[@]}; i++)); do
        if [[ "${args[i]}" == --port ]]; then args[i+1]=$port; break; fi
    done
    printf '%s\n' "${args[@]}" > "$destination/engine-argv.txt"
    CUDA_VISIBLE_DEVICES=0,1 "${args[@]}" > "$destination/engine.log" 2>&1 &
    server=$!
    ready=
    for ((attempt=0; attempt<210; attempt++)); do
        if ! kill -0 "$server" 2>/dev/null; then tail -30 "$destination/engine.log" >&2; exit 1; fi
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null |
           jq -e '.status == "ok"' >/dev/null; then ready=yes; break; fi
        sleep 1
    done
    test "$ready" = yes
    python3 -u gpqa_forced.py --tasks "$tasks" --output "$destination/responses.jsonl" --model "$role" --port "$port"
    cleanup
    python3 -u grade.py --tasks "$tasks" --responses "$destination/responses.jsonl" --output "$destination/grades.json"
done
python3 paired.py "$root/reference/grades.json" "$root/candidate/grades.json" --output "$root/paired.json"
