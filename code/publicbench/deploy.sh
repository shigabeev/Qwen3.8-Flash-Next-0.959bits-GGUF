#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359/llama-server
presets=/var/tmp/codex-qwen38-1000/auto-models.ini
alias=flash-next-subbit
name=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS
model="$HOME/qwen-subbit-2026-11-23/candidates/sc117-e192-h2-counts-ea9f82b8-p3_15/$name-00001-of-00002.gguf"
test -s "$model"
test -s "${model/-00001-of-00002/-00002-of-00002}"
if grep -qxF "[$alias]" "$presets"; then
    curl --noproxy '*' -fsS http://127.0.0.1:18085/v1/models | jq -e --arg alias "$alias" '.data | any(.id == $alias)' >/dev/null
    exit 0
fi
staged=$(mktemp "$(dirname "$presets")/auto-models.next.XXXXXX")
preflight=
cleanup() {
    if [[ -n "$preflight" ]]; then kill "$preflight" 2>/dev/null || true; wait "$preflight" 2>/dev/null || true; fi
    rm -f -- "$staged"
}
trap cleanup EXIT
cp -p "$presets" "$staged"
printf '\n[%s]\nmodel = %s\nctx-size = 65536\n' "$alias" "$model" >> "$staged"
port=$(python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)
check_models() {
    local at=$1
    for ((attempt=0; attempt<20; attempt++)); do
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$at/v1/models" 2>/dev/null |
           jq -e --arg alias "$alias" '[.data[].id] | sort == (["sc117-iq2-xs", "sc117-iq2-xs-long", $alias] | sort)' >/dev/null; then
            return 0
        fi
        sleep 1
    done
    return 1
}
"$runtime" --models-preset "$staged" --models-max 1 --models-autoload --host 127.0.0.1 --port "$port" > deploy-preflight.log 2>&1 &
preflight=$!
check_models "$port"
kill "$preflight"
wait "$preflight" || true
preflight=
# Avoid replacing a service while one of its models is serving traffic.
curl --noproxy '*' -fsS --max-time 5 http://127.0.0.1:18085/v1/models |
    jq -e '.data | length == 2 and all(.[]; .status.value == "sleeping" or .status.value == "unloaded")' >/dev/null
cp -p "$presets" auto-models.before-subbit.ini
cp -p "$staged" auto-models.deployed.ini
mv -T "$staged" "$presets"
if ! sudo -n systemctl restart qwen-auto.service || ! check_models 18085; then
    cp -p auto-models.before-subbit.ini "$staged"
    mv -T "$staged" "$presets"
    sudo -n systemctl restart qwen-auto.service
    exit 1
fi
systemctl is-active qwen-auto.service
echo "Registered $alias in the loopback llama.cpp router"
