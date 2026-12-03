#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
export PYTHONPATH="$PWD/vendor/gguf-py"
source=/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
ref=results/sc117-reference-bwrap

run_trial() {
  local name=$1 model=$2
  shift 2
  "$py" -u bwrap/trial.py --sandbox bwrap --name "$name" --model "$model" "$@"
}

"$py" bwrap/eval.py --check-sandbox --sandbox bwrap
run_trial sc117-reference-bwrap "$source" --suite plus
name=sc117-e192-h2-counts-ea9f82b8-p3_15
run_trial "$name-bwrap" "candidates/$name/${source##*/}" --suite plus --baseline "$ref"
run_trial sc117-reference-bwrap "$source" --suite dev holdout
for experts in 206 166; do
  name="sc117-e$experts-h2-counts-ea9f82b8-p3_15"
  run_trial "$name-bwrap" "candidates/$name/${source##*/}" --suite dev holdout --baseline "$ref"
done

coder=$(jq -r '.files[0].path' models/coder/download.json)
ninnix=$(jq -r '.files[0].path' models/ninnix/download.json)
run_trial coder-reference-bwrap "$coder" --suite dev holdout
name=ninnix-e200-h2-router-norm
if [[ ! -s "candidates/$name/${ninnix##*/}" ]]; then
  "$py" - <<'PY'
from loop import build, get_source
build("ninnix", get_source("ninnix"), "ninnix-e200-h2-router-norm", 200, 2, None, "router-norm", None)
PY
fi
run_trial "$name-bwrap" "candidates/$name/${ninnix##*/}" --suite dev holdout --baseline results/coder-reference-bwrap
"$py" analyze_artifacts.py
