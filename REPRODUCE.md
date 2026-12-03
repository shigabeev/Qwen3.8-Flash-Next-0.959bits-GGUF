# Reproduce the sub-1-BPW Flash-Next recovery

The winning checkpoint is **REAP16 with four lookup heads and the rank-8 repair adapter**, at **21,204,165,504 bytes** or **0.9586842185 effective BPW**. The release preserves the exact GGUF files used for the benchmark. The recovery and earlier benchmark archives preserve generated answers, item-level grades, the scored screen, the comparison baselines, and the source needed to regenerate them.

## Inference with the release files

Download all three GGUF files into one directory. Their original filenames, byte counts, and roles are below.

| Role | File | Bytes |
| --- | --- | ---: |
| 130-expert trunk | `Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf` | 13,045,640,480 |
| Detached lookup table, retained heads 2, 3, 13, 15 | `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf` | 7,200,037,184 |
| Rank-8 expert repair, exported in FP16 | `Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf` | 958,487,840 |

The lookup table's filename comes from its SC117 source shard. Pass it explicitly with `--ple`. The effective BPW calculation is `8 × 21,204,165,504 / 176,943,899,520`. The denominator is the original full text-model parameter count, and the numerator includes the trunk, PLE, and adapter.

The measured runtime was Linux x86_64 on two RTX 4090s, using CUDA llama.cpp tag `b12359` at `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`. The full suite used one worker per GPU and four 4,096-token slots per worker. The command below starts one of those workers. Point `LLAMA_BIN` at the directory containing the pinned executable and shared libraries, and `GGUF_DIR` at the downloaded checkpoint directory.

```bash
export LLAMA_BIN=/path/to/llama-b12359
export GGUF_DIR=/path/to/gguf-files

CUDA_VISIBLE_DEVICES=0 "$LLAMA_BIN/llama-server" \
  -m "$GGUF_DIR/Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf" \
  --ple "$GGUF_DIR/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf" \
  --lora-scaled "$GGUF_DIR/Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf:1" \
  --alias candidate --host 127.0.0.1 --port 18086 \
  --ctx-size 16384 --parallel 4 --threads 6 --threads-batch 6 \
  --load-mode mmap --lazy-mode on --cache-ram 0 --cache-type-k f16 --cache-type-v f16 \
  --flash-attn on --batch-size 1024 --ubatch-size 512 \
  --jinja --reasoning-format deepseek --chat-template-kwargs '{"enable_thinking":false}' \
  --temp 0 --seed 217
```

From another terminal, verify that the local service answers.

```bash
curl --fail --silent http://127.0.0.1:18086/health
curl --fail --silent http://127.0.0.1:18086/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"candidate","messages":[{"role":"user","content":"What is 2+2?"}],"temperature":0,"seed":217,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

Use the release checksum manifest to verify the downloaded weights. The original benchmark command lines and GPU visibility for each worker are under `runs/reap16-4head-recovery/full/gpu{0,1}` in the recovery evidence. [llama.cpp b12359 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)

## Assemble a replay workspace

[Download the reproduction bundle](reports/flash-next-reproduction.zip). It contains the
frozen coding and math inputs, grader, all 618 winning responses, paired scores, and sources for the
eight experiment arms. GPQA question text is prepared locally from the pinned source to respect the
dataset's terms. The replay fetches that source when the task file is absent.

```bash
mkdir -p flash-next-replay
unzip -q reports/flash-next-reproduction.zip -d flash-next-replay
cd flash-next-replay
bash replay.sh
```

Supply your local copy of the pinned CSV with
`python3 publicbench/gpqa.py prepare --source /path/to/gpqa_diamond.csv --output publicbench/gpqa_diamond.tasks.jsonl`
to replay offline. The GPQA preparation step checks the CSV digest.
[GPQA dataset terms](https://huggingface.co/datasets/Idavidrein/gpqa)

The release root contains [environment.txt](environment.txt) and [verify_release.py](verify_release.py).
The first records versions and binary SHA-256 values. The second verifies the checkpoint and report files.

## Rebuild the benchmark manifests

Use Linux with Bubblewrap user namespaces, system `/usr/bin/python3` and its NumPy, `prlimit` from util-linux, and Python 3.14 for the outer benchmark driver. The grader runs code in an isolated Bubblewrap worker using the archived EvalPlus modules from `26d6d00bb1fd0fa37f39c99d5290da67891d1c5e`. Install `psutil` into the dependency mount for the **system Python ABI**.

```bash
cd publicbench
mkdir -p data
curl -fL https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz \
  -o data/HumanEvalPlus-v0.1.10.jsonl.gz
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl \
  -o data/gsm8k-test.jsonl
python3 make_tasks.py
python3 gpqa.py prepare --output gpqa_diamond.tasks.jsonl
python3 -m pip install --target grader-deps psutil==7.2.2
python3 grade.py --preflight
cd ..
```

If system Python uses externally managed environments, use a virtual environment with the same Python version for the `pip --target` command. The sandbox still runs `/usr/bin/python3`.

| Manifest | Entries | SHA-256 |
| --- | ---: | --- |
| `tasks-humanevalplus.jsonl` | 164 | `da024b5f804b3824ee9e61ee2217860b219a779fbbe9bc2a6bf12b16ccc088c7` |
| `tasks-gsm8k.jsonl` | 256 | `81b31f166681bc6c4a65b62ec6f18188fb38a9d34150b28491b5fceda48c3be5` |
| `gpqa_diamond.tasks.jsonl` | 198 | `43cfe23349fec75900abf02ae7bcee5d420c1ba09e960f54a2ed9f80cf729327` |

HumanEval and HumanEval+ share the same 164 completions with a 1,024-token output cap. GSM8K uses a deterministic subset of the official 1,319-item test split, a 768-token output cap, and the final numeric answer after `####` for the strict score. GPQA uses all 198 Diamond items, seed-0 option permutation, an 8-token output cap, and the grammar `root ::= "Answer: " [ABCD]`. The benchmark makes one greedy draw per prompt, uses seed 217, disables thinking and prompt caching, and scores pairing by stable item ID. Archived scores for the earlier unconstrained GPQA run accompany the forced-choice results. The recovery comparisons use the **forced-choice** grades. [EvalPlus v0.1.10 test release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [GSM8K source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) · [GPQA prompt source](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)

## Regrade the exact archived answers

This reproduces the score from the exact generation records without loading any GGUF. Run from the assembled workspace root.

```bash
run=recovery/runs/reap16-4head-recovery/full
python3 publicbench/grade.py \
  --tasks publicbench/tasks-humanevalplus.jsonl publicbench/tasks-gsm8k.jsonl publicbench/gpqa_diamond.tasks.jsonl \
  --responses "$run/responses.jsonl" --output "$run/replay-grades.json"

python3 - "$run" <<'PY'
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("recovery").resolve()))
from benchmark import compare

run = Path(sys.argv[1])
recorded = json.loads((run / "grades.json").read_text())
replay = json.loads((run / "replay-grades.json").read_text())
assert recorded["responses_sha256"] == replay["responses_sha256"]
assert recorded["task_manifest_sha256"] == replay["task_manifest_sha256"]
metric_map = lambda report: {row["id"]: row["metrics"] for row in report["tasks"]}
assert metric_map(recorded) == metric_map(replay)
output = run / "replay"
output.mkdir(exist_ok=True)
compare(output, replay, "full")
assert json.loads((run / "paired.json").read_text()) == json.loads((output / "paired.json").read_text())
PY

python3 recovery/report.py --raw recovery --output replay-report.md
```

Expected totals are **144/164 HumanEval**, **137/164 HumanEval+**, **156/256 strict GSM8K**, and **47/198 forced-choice GPQA**. The matched SC117 baselines are 157/164, 152/164, 241/256, and 100/198 respectively. The older 0.951-BPW E192 scores are 78/164, 74/164, 18/256, and 53/198. The report also shows the complement of the 80-item candidate-selection screen.

## Generate fresh responses with both GPUs

Start this from the assembled workspace root. Stop any manual benchmark worker first. Save the recorded output directory under another name so the benchmark harness creates a fresh `full` directory. Set `LLAMA_BIN` and `GGUF_DIR` as in the inference section.

```bash
python3 - "$LLAMA_BIN/llama-server" <<'PY'
from pathlib import Path
import sys

path = Path("publicbench/bench-candidate/engine-argv.txt")
argv = path.read_text().splitlines()
assert argv[0].endswith("/llama-server")
argv[0] = str(Path(sys.argv[1]).resolve(strict=True))
path.write_text("\n".join(argv) + "\n")
PY

mv recovery/runs/reap16-4head-recovery/full recovery/recorded-final
python3 -u recovery/benchmark.py \
  --name reap16-4head-recovery --mode full \
  --model "$GGUF_DIR/Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf" \
  --ple "$GGUF_DIR/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf" \
  --adapter "$GGUF_DIR/Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf" --scale 1

python3 recovery/report.py --raw recovery --output fresh-run-report.md
```

The exact candidate name activates two independent workers, one on each GPU. Each suite is split by alternating source-order items. The harness writes the fresh `responses.jsonl`, `grades.json`, `paired.json`, and per-worker invocation details under `recovery/runs/reap16-4head-recovery/full/`. It resumes completed items in the same protocol. Use the same runtime and hardware for the closest generation match. Fresh generation can differ across hardware, builds or batch execution. The previous section provides an exact grade replay from the released answers.

## Rebuild the winner from the inputs

The published expert donor and learned adapter come from REAP16 revision `34541a95416402e67e5f066023e58fa60d5bc10a`. The packager preserves 130 donor experts and their identity order, restores two full heads per n-gram order using the archived energy ranking with heads 3 and 15 fixed, and casts the donor adapter to FP16 for storage. It verifies the table geometry and the strict budget. The headlines use this repacked donor repair. The locally trained vocabulary-head variants are separate controls.

Download and verify the original SC117 `IQ2_XS` shards. The pair totals 68,465,153,504 bytes. The 3.6 GB two-head and 7.2 GB four-head derivatives are built from the PLE in the second shard. Keep both original shards in the same directory.

```bash
sc117_repo=SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF
sc117_revision=90a3350cd800ec1fe0d1660a38414ad9e985782f
sc117_stem=Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS
hf download "$sc117_repo" --revision "$sc117_revision" --local-dir source-models/sc117 \
  "IQ2_XS/$sc117_stem-00001-of-00002.gguf" "IQ2_XS/$sc117_stem-00002-of-00002.gguf"
(
  cd source-models/sc117/IQ2_XS
  printf '%s  %s\n' \
    4acc3ebb5050d20117bdc77fc39200e709dfe2b2367f3522c95b9112a30aff81 "$sc117_stem-00001-of-00002.gguf" \
    316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113 "$sc117_stem-00002-of-00002.gguf" \
    | sha256sum -c -
)
export SC117_FIRST="$PWD/source-models/sc117/IQ2_XS/$sc117_stem-00001-of-00002.gguf"

git clone https://github.com/ggml-org/llama.cpp.git vendor/llama.cpp
git -C vendor/llama.cpp checkout --detach dd53f70d089f8b57db9d9e4f44f3201a16668637
export PYTHONPATH="$PWD:$PWD/vendor/llama.cpp/gguf-py"

# Use a training environment with NumPy, huggingface_hub, and CUDA PyTorch for the full campaign.
# Preserve the archived manifest so this downloader can produce a fresh one.
mv recovery/models/reap16/download.json recovery/models/reap16/download.recorded.json
python3 recovery/download_reap16.py
python3 recovery/reap16_build.py --sc117 "$SC117_FIRST" \
  --ranking calibration/sc117-ple-ranking.json \
  --output recovery/rebuilt-reap16
```

The downloadable donor source files are verified at build time against the SHA-256 digests built into `download_reap16.py`. The archived winning candidate files and exact layouts are recorded in `recovery/candidates/reap16-eall-h4-f16/build.json` and `recovery/candidates/reap16-eall-h4-f16/allocation.json`. [Pinned SC117 reference](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/90a3350cd800ec1fe0d1660a38414ad9e985782f/IQ2_XS) · [Pinned REAP16 donor](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-16GB-GGUF/tree/34541a95416402e67e5f066023e58fa60d5bc10a)

## Rebuild and run all eight candidate arms

For the previous E192 baseline and the local KD/QAT controls, rebuild the E192 pair with its frozen layer-by-layer expert allocation and heads 3 and 15. Preserve the archived allocation JSON by copying it to a separate input path. Run in a fresh workspace or set aside any prior model outputs before using the same destination.

```bash
student=candidates/sc117-e192-h2-counts-ea9f82b8-p3_15
cp "$student/allocation.json" calibration/e192-frozen-allocation.json
mv "$student" "$student-recorded"
mkdir -p ple-cache/e192
python3 ple.py --input "${SC117_FIRST/-00001-of-00002/-00002-of-00002}" \
  --model "$SC117_FIRST" --head-ids 3,15 \
  --output ple-cache/e192/table.gguf --metadata-output ple-cache/e192/ple.json
python3 prune.py --input "$SC117_FIRST" --keep 192 --method explicit \
  --scores calibration/e192-frozen-allocation.json \
  --metadata-overrides ple-cache/e192/ple.json --peer-override ple-cache/e192/table.gguf \
  --output "$student"
```

The historical shell wrappers use three host-specific paths. Before running them, either place the files at those paths or substitute the paths in your workspace copies of the scripts.

| Archived location | Expected local resource |
| --- | --- |
| `/var/tmp/codex-qwen38-1000/runtime/system-cuda/llama-b12359` | `LLAMA_BIN`, including the server, tokenizer, and matching `libllama.so`, `libggml.so`, and `libggml-base.so` |
| `/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf` | `SC117_FIRST` |
| `$HOME/littlebit-repro-2026-11-23/.venv/bin/python` | Training Python with CUDA PyTorch, NumPy, and the pinned GGUF library |

For the wrappers' `vendor/gguf-py` path, create a symlink to `llama.cpp/gguf-py` from inside `vendor`. The wrappers assume Linux tools including `flock` and a C++17 compiler for native activation capture. Public evaluation requires the Bubblewrap grader above. The full training rerun also uses the GSM8K training split, MBPP, and Python standard-library source for the hybrid lookup corpus.

```bash
ln -s llama.cpp/gguf-py vendor/gguf-py
mkdir -p recovery/calibration
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl \
  -o recovery/calibration/gsm8k-train.jsonl
curl -fL https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl \
  -o recovery/calibration/mbpp.jsonl
(
  cd recovery/calibration
  printf '%s\n' \
    '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465  gsm8k-train.jsonl' \
    'ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f  mbpp.jsonl' | sha256sum -c -
)
```

Update `publicbench/bench-candidate/engine-argv.txt` with the executable-path snippet in the fresh-generation section. Move the archived derived state into a separate directory before running the campaign. In particular, the capture script treats the archived `shape.txt` as a completion marker, so move the original teacher and student capture directories before regenerating their binary arrays. Leave the freshly downloaded donor in `recovery/models/reap16`.

```bash
mkdir -p recorded-recovery
mv recovery/{candidates,runs,kd-corpus,ple-corpus,ple-hybrid,student-capture,teacher-capture,results.tsv,shortlist.json} recorded-recovery/
python3 recovery/reap16_build.py --sc117 "$SC117_FIRST"
bash recovery/build_ple.sh
bash recovery/capture_pair.sh
bash recovery/train_recovery.sh
bash recovery/float_control.sh
python3 -u recovery/campaign.py --ignore-live
python3 recovery/report.py --raw recovery --output full-campaign-report.md
```

The native capture records 10,946 scored assistant token positions from the same 256 conversation sequences, with 248,320 vocabulary entries, a 2,560-wide student activation, teacher top 64 plus residual mass, temperature 2, batch 64, and stride 2. The frozen sequence IDs and hashes are in `recovery/kd-corpus/manifest.json`. The layer/position and student activation arrays are generated by `capture_pair.sh`. The 320-step native QAT and float-KD controls update the same 6,144 selected output rows and both export native Q8_0. The separate rank-64 output LoRA uses matched teacher/student captures and next-token loss. Control metrics and all non-head tensor SHA-256 digests are included in the evidence.

The screen contains 24 HumanEval+, 24 GSM8K, and 32 GPQA items selected by hashing `flash-next-kd-screen-v1:` plus each stable item ID. The loop ranks eligible candidates by the unweighted mean of the three accuracies and uses total bytes as the tie-breaker. It evaluates the selected candidate on all 618 prompts and writes a separate comparison on the 538 prompts outside the selection screen. All eight screen comparisons, the final run, and decoder logs are preserved under `recovery/`. The older matched baseline scores are taken from `publicbench/bench-{reference,candidate}/grades.json` for coding/math and `publicbench/gpqa-forced/{reference,candidate}/grades.json` for GPQA. [Qwen4Exp graph and capture ABI](https://github.com/ggml-org/llama.cpp/blob/b12359/src/models/qwen4exp.cpp)
