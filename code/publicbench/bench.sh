#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
engine=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359/llama-server
base=/var/tmp/codex-qwen38-1000/models
name=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
candidate="$HOME/qwen-subbit-2026-11-23/candidates/sc117-e192-h2-counts-ea9f82b8-p3_15/$name"
workers="${BENCH_PARALLEL:-4}"
screens=("$@")
if [[ ${#screens[@]} == 0 ]]; then screens=(reference candidate); fi
server=
monitor=
cleanup() {
    if [[ -n "$server" ]]; then
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    fi
    if [[ -n "$monitor" ]]; then
        sleep 1
        kill -TERM "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
        monitor=
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
mark() { python3 vram.py mark --output "$dir/events.jsonl" "$1"; }

for role in "${screens[@]}"; do
    case "$role" in
        reference) model="$base/$name" ;;
        candidate) model="$candidate" ;;
        *) printf 'Unexpected role %s\n' "$role" >&2; exit 2 ;;
    esac
    test -s "$model"
    dir="bench-$role"
    mkdir -p "$dir"
    sample="$dir/vram-$(date +%s).jsonl"
    port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
    args=("$engine" -m "$model" --alias "$role" --host 127.0.0.1 --port "$port"
        --ctx-size "$((4096 * workers))" --parallel "$workers" --threads 6 --threads-batch 6
        --tensor-split 19,23 --load-mode mmap --lazy-mode on --cache-ram 0
        --cache-type-k f16 --cache-type-v f16 --flash-attn on
        --batch-size 1024 --ubatch-size 512 --jinja --reasoning-format deepseek
        --chat-template-kwargs '{"enable_thinking":false}' --temp 0 --seed 217)
    printf '%s\n' "${args[@]}" > "$dir/engine-argv.txt"
    : > "$dir/worker.pid"
    python3 vram.py sample --output "$sample" --pid-file "$dir/worker.pid" --interval 1 &
    monitor=$!
    mark pre_load
    sleep 2
    mark loading
    CUDA_VISIBLE_DEVICES=0,1 "${args[@]}" > "$dir/engine.log" 2>&1 &
    server=$!
    printf '%d\n' "$server" > "$dir/worker.pid"
    ready=
    for ((attempt=0; attempt<220; attempt++)); do
        if ! kill -0 "$server" 2>/dev/null; then
            tail -45 "$dir/engine.log" >&2
            exit 1
        fi
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" 2>/dev/null |
           jq -e '.status == "ok"' >/dev/null; then ready=yes; break; fi
        sleep 1
    done
    if [[ "$ready" != yes ]]; then tail -30 "$dir/engine.log" >&2; exit 1; fi
    mark loaded_idle
    curl --noproxy '*' -fsS --max-time 8 "http://127.0.0.1:$port/props" > "$dir/props.json"
    sleep 3
    for item in gpqa_diamond.tasks tasks-humanevalplus tasks-gsm8k; do
        case "$item" in
            gpqa_diamond.tasks) suite=gpqa-diamond ;;
            tasks-humanevalplus) suite=humanevalplus ;;
            tasks-gsm8k) suite=gsm8k ;;
        esac
        mark "generating_$suite"
        python3 -u generate.py --port "$port" --model "$role" --workers "$workers" \
            --tasks "$item.jsonl" --output "$dir/$suite.jsonl"
    done
    mark post_generation
    sleep 2
    mark unloading
    cleanup
    python3 vram.py summarize "$sample" --events "$dir/events.jsonl" --json > "$dir/vram.json"
done
