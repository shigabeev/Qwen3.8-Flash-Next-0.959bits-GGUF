#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
runtime=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359
teacher=/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
student="candidates/sc117-e192-h2-counts-ea9f82b8-p3_15/${teacher##*/}"
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/vendor/gguf-py"
g++ -std=c++17 -O3 -I recovery/teacher/vendor recovery/teacher/capture.cpp -L "$runtime" \
    -Wl,-rpath,"$runtime" -lllama -lggml -lggml-base -pthread -o recovery/teacher/capture
if [[ ! -s recovery/kd-corpus/manifest.json ]]; then
    "$py" -u recovery/kd_corpus.py --model "$teacher" --tokenizer "$runtime/llama-tokenize" \
        --gsm-train recovery/calibration/gsm8k-train.jsonl --mbpp recovery/calibration/mbpp.jsonl --output-dir recovery/kd-corpus
fi
head -2 recovery/kd-corpus/tokens.txt > recovery/kd-corpus/pilot-tokens.txt
exec 9>trial.lock
flock 9
for kind in pilot capture; do
    corpus=recovery/kd-corpus/tokens.txt
    if [[ "$kind" == pilot ]]; then corpus=recovery/kd-corpus/pilot-tokens.txt; fi
    for side in teacher student; do
        model=${!side}
        dest="recovery/$side-$kind"
        if [[ ! -s "$dest/shape.txt" ]]; then
            recovery/teacher/capture "$side" "$model" "$corpus" "$dest" "$runtime" --batch 64 --stride 2 > "$dest.log" 2>&1
        fi
        printf '%s ' "$dest"
        cat "$dest/shape.txt"
    done
done
