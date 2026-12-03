#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
model=$(find candidates/sc117-e192-h2-counts-ea9f82b8-p3_15 -maxdepth 1 -name '*00001-of-00002.gguf')
export PYTHONPATH="$PWD:$PWD/vendor/gguf-py" CUDA_VISIBLE_DEVICES=1
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
mkdir -p recovery/candidates
for side in teacher student; do test -s "recovery/$side-capture/shape.txt"; done
exec 9>trial.lock
flock 9
if [[ ! -s recovery/candidates/sc117-kd-r64.gguf ]]; then
  "$py" -u recovery/teacher/train.py --teacher recovery/teacher-capture --student recovery/student-capture \
     --base "$model" --output recovery/candidates/sc117-kd-r64.gguf --device cuda --steps 320 --rank 64 --eval-every 80
fi
for treatment in ptq qat; do
  steps=0
  if [[ "$treatment" == qat ]]; then steps=320; fi
  out="recovery/candidates/sc117-$treatment-q8-head"
  if [[ ! -s "$out/qat.json" ]]; then
    "$py" -u recovery/qat_head.py --model "$model" --teacher recovery/teacher-capture --student recovery/student-capture \
       --output-dir "$out" --steps "$steps" --train-rows 6144 --batch-size 32 --device cuda:0
  fi
done
