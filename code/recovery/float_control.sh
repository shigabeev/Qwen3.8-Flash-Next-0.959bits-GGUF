#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
export PYTHONPATH="$PWD:$PWD/vendor/gguf-py" OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
model=$(find candidates/sc117-e192-h2-counts-ea9f82b8-p3_15 -maxdepth 1 -name '*00001-of-00002.gguf')
output=recovery/candidates/sc117-float-kd-q8-head
if [[ ! -s "$output/qat.json" ]]; then
    CUDA_VISIBLE_DEVICES=1 flock trial.lock "$py" -u recovery/qat_head.py --model "$model" \
        --teacher recovery/teacher-capture --student recovery/student-capture --output-dir "$output" \
        --steps 320 --train-rows 6144 --batch-size 32 --device cuda:0 --training-mode float
fi
new=$(find "$output" -maxdepth 1 -name '*00001-of-00002.gguf')
flock trial.lock python3 -u recovery/benchmark.py --name sc117-float-kd-q8-head --model "$new"
