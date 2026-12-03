#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
export PYTHONPATH="$root/vendor/gguf-py"
python_bin="$HOME/littlebit-repro-2026-11-23/.venv/bin/python"
runtime=/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359
family=${1:-sc117}
case "$family" in
  sc117)
    model=/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf
    experts=512
    dimensions=192:2
    ;;
  ninnix)
    model=$(jq -r '.files[0].path' models/ninnix/download.json)
    experts=256
    dimensions=200:2
    ;;
  *) printf 'Unknown calibration family %s\n' "$family" >&2; exit 2 ;;
esac

"$python_bin" prepare_calibration.py
mkdir -p calibration
if [[ ! -s calibration/token-ids.json ]]; then
  "$runtime/llama-tokenize" -m "$model" -f calibration.txt --ids --no-bos \
    > calibration/token-ids.json 2> calibration/tokenizer.log
fi
if [[ ! -s "calibration/$family-ple-ranking.json" ]]; then
  "$python_bin" ple_scores.py --model "$model" --ple "${model/-00001-of-00002/-00002-of-00002}" \
    --tokens calibration/token-ids.json --output "calibration/$family-ple-ranking.json"
fi
if [[ ! -s "calibration/$family-imatrix.gguf" ]]; then
  timeout 1200 "$runtime/llama-imatrix" -m "$model" -f calibration.txt -c 512 -b 512 -ub 512 \
    --chunks 16 --no-ppl --load-mode mmap --lazy-mode on --tensor-split 19,23 \
    --threads 6 -o "calibration/$family-imatrix.gguf" > "calibration/$family-imatrix.log" 2>&1
fi

"$python_bin" imatrix_scores.py --input "calibration/$family-imatrix.gguf" --experts "$experts" \
  --metric diagonal-output-energy --model "$model" --sample-rows 64 --seed 42 \
  --output "calibration/$family-routing.json"

"$python_bin" -u loop.py --family "$family" --ranker counts --scores "calibration/$family-routing.json" \
  --only "$dimensions" --holdout 1

"$python_bin" -u loop.py --family "$family" --ranker counts --scores "calibration/$family-routing.json" \
  --ple-ranking "calibration/$family-ple-ranking.json" --only "$dimensions" --holdout 1
