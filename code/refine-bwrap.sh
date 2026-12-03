#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
export PYTHONPATH="$PWD/vendor/gguf-py"

name=sc117-e192-h2-counts-ea9f82b8
source=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
if [[ -s results/sc117-reference-bwrap/dev.json ]]; then
  "$py" -u bwrap/trial.py --sandbox bwrap --name "$name-bwrap" --model "candidates/$name/$source" \
    --suite dev --baseline results/sc117-reference-bwrap
fi

name=ninnix-e200-h2-ridge
source=Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-IQ2_XXS-00001-of-00002.gguf
if [[ -s results/coder-reference-bwrap/dev.json ]]; then
  "$py" -u bwrap/trial.py --sandbox bwrap --name "$name-bwrap" --model "candidates/$name/$source" \
    --lora "ple-cache/ninnix/$name/ple-lora.gguf" --suite dev holdout --baseline results/coder-reference-bwrap
fi

"$py" analyze_artifacts.py
