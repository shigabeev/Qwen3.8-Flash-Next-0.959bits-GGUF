#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
checkpoint="${GGUF_DIR:-$root/checkpoint}"
server="${LLAMA_SERVER:-llama-server}"
port="${PORT:-18086}"

trunk="$checkpoint/trunk.gguf"
lookup="$checkpoint/ple-lookup.gguf"
adapter="$checkpoint/expert-repair-lora.gguf"

for file in "$trunk" "$lookup" "$adapter"; do
    if [[ ! -r "$file" ]]; then
        printf 'Missing checkpoint file: %s\n' "$file" >&2
        exit 1
    fi
done

exec "$server" \
    -m "$trunk" --ple "$lookup" --lora-scaled "$adapter:1" \
    --alias candidate --host 127.0.0.1 --port "$port" \
    --ctx-size 16384 --parallel 4 --threads 6 --threads-batch 6 \
    --load-mode mmap --lazy-mode on --cache-ram 0 --cache-type-k f16 --cache-type-v f16 \
    --flash-attn on --batch-size 1024 --ubatch-size 512 \
    --jinja --reasoning-format deepseek --chat-template-kwargs '{"enable_thinking":false}' \
    --temp 0 --seed 217
