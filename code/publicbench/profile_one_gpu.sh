#!/usr/bin/env bash
# Profile a temporary loopback router on physical GPU 1.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
engine=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359/llama-server
source=auto-models.deployed.ini
variant=flash-next-subbit
ini=$(mktemp)
router=
cleanup() {
    if [[ -n "$router" ]]; then kill "$router" 2>/dev/null || true; wait "$router" 2>/dev/null || true; fi
    rm -f -- "$ini"
}
trap cleanup EXIT
awk '
  /^\[/ { take = ($0 == "[*]" || $0 == "[flash-next-subbit]") }
  /^version/ { print; next }
  take {
    if ($0 ~ /^fit-target/) print "fit-target = 1024"
    else print
  }
' "$source" > "$ini"
port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
CUDA_VISIBLE_DEVICES=1 "$engine" --models-preset "$ini" --models-max 1 --models-autoload \
    --host 127.0.0.1 --port "$port" > one-gpu-router.log 2>&1 &
router=$!
ready=
for ((attempt=0; attempt<35; attempt++)); do
    if ! kill -0 "$router" 2>/dev/null; then tail -25 one-gpu-router.log >&2; exit 1; fi
    if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" 2>/dev/null |
       jq -e --arg model "$variant" '.data | any(.id == $model)' >/dev/null; then
        ready=yes
        break
    fi
    sleep 1
done
test "$ready" = yes
python3 -u profile_service.py --model "$variant" --port "$port" --router-pid "$router" --output single-gpu-64k
