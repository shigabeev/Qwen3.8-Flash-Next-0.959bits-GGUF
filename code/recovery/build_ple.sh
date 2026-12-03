#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359
source=/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/vendor/gguf-py"
"$py" -u recovery/allocation/ple_corpus.py --gsm-train recovery/calibration/gsm8k-train.jsonl --model "$source" \
    --tokenizer "$runtime/llama-tokenize" --math-items 5200 --output-dir recovery/ple-corpus
"$py" -u recovery/allocation/compact_ple.py --model "$source" --input "${source/-00001-of-00002/-00002-of-00002}" \
    --tokens recovery/ple-corpus/train-ids.json --heldout-tokens recovery/ple-corpus/holdout-ids.json --full-heads 3,15 \
    --table-max-bytes 4400000000 --output-dir recovery/ple-hybrid
"$py" -u prune.py --input "$source" --keep 192 --method explicit \
    --scores candidates/sc117-e192-h2-counts-ea9f82b8-p3_15/allocation.json \
    --metadata-overrides recovery/ple-hybrid/ple.json --peer-override recovery/ple-hybrid/compact.ple.gguf \
    --output recovery/candidates/sc117-hybrid-ple
