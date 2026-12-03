# Flash-Next quality recovery below 1 BPW

**REAP16 + 4 lookup heads + expert repair** won the fixed screen. Its complete text artifact uses **21.204 GB at 0.95868 effective BPW**. The budget counts all required GGUF shards, lookup tables and loaded adapters against the original 176.94B text-model elements.

## Same public benchmarks

| Benchmark | SC117 | Previous 0.951 BPW | Selected recovery | Δ vs SC117 | Δ vs previous | Paired 95% interval vs SC117 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval | 157/164 (95.7%) | 78/164 (47.6%) | 144/164 (87.8%) | -7.9 pp | +40.2 pp | [-13.4, -3.0] pp |
| HumanEval+ | 152/164 (92.7%) | 74/164 (45.1%) | 137/164 (83.5%) | -9.1 pp | +38.4 pp | [-14.6, -3.7] pp |
| GSM8K | 241/256 (94.1%) | 18/256 (7.0%) | 156/256 (60.9%) | -33.2 pp | +53.9 pp | [-39.1, -27.0] pp |
| GPQA Diamond, forced choice | 100/198 (50.5%) | 53/198 (26.8%) | 47/198 (23.7%) | -26.8 pp | -3.0 pp | [-34.8, -18.2] pp |

Every run used one greedy draw, thinking disabled, four 4K FP16-KV slots per worker, and the pinned llama.cpp b12359 runtime. The selected full run used two independent workers with four slots each, one on each GPU. HumanEval and HumanEval+ share all 164 generated answers. GSM8K uses the same fixed 256 test prompts. GPQA uses all 198 questions with the same forced-choice grammar. The baseline scores are the saved matched SC117 and 192-expert generations. [EvalPlus](https://github.com/evalplus/evalplus) · [GSM8K](https://github.com/openai/grade-school-math) · [GPQA](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)

The selected run returned 0 blank coding answers out of 164. The earlier 0.951 BPW run returned 68.

### Items outside the selection screen

| Benchmark | SC117 | Previous 0.951 BPW | Selected recovery | Δ vs SC117 | Δ vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 132/140 (94.3%) | 65/140 (46.4%) | 119/140 (85.0%) | -9.3 pp | +38.6 pp |
| GSM8K | 219/232 (94.4%) | 16/232 (6.9%) | 140/232 (60.3%) | -34.1 pp | +53.4 pp |
| GPQA Diamond, forced choice | 81/166 (48.8%) | 44/166 (26.5%) | 43/166 (25.9%) | -22.9 pp | -0.6 pp |

## Autoresearch screen

The fixed screen selected 24 coding, 24 math, and 32 science items by a deterministic hash of the stable IDs. Selection used the equal-weight mean of the three benchmark accuracies. Public evaluation items were excluded from training. The full-run scores above include every question and show the complement separately.

| Variant | Effective BPW | HumanEval+ | GSM8K | GPQA | Selection mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| REAP16 + 4 lookup heads + expert repair | 0.95868 | 19/24 | 16/24 | 6/32 | 54.9% |
| REAP16 + 4 lookup heads | 0.91535 | 17/24 | 17/24 | 3/32 | 50.3% |
| 192 experts + float KD, packed Q8_0 | 0.96594 | 19/24 | 6/24 | 10/32 | 45.1% |
| 192 experts + Q8_0 head, QAT | 0.96594 | 18/24 | 5/24 | 10/32 | 42.4% |
| Hybrid PLE + trained head LoRA | 0.98829 | 17/24 | 7/24 | 7/32 | 40.6% |
| 192 experts + trained head LoRA | 0.95213 | 18/24 | 5/24 | 6/32 | 38.2% |
| 192 experts + hybrid PLE | 0.98684 | 16/24 | 6/24 | 7/32 | 37.8% |
| 192 experts + Q8_0 head, PTQ | 0.96594 | 6/24 | 2/24 | 9/32 | 20.5% |

## Training and allocation

The rank-64 output LoRA used aligned SC117 top-64 probabilities, residual mass, and a next-token loss on independent math and code continuations. On 2,243 validation token positions, held-out grouped teacher KL fell from 0.1696 to 0.1112 nats. First-target KL went from 0.4498 to 0.1523. The serialized adapter adds 32.11 MB. [GSM8K training data](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) · [MBPP training examples](https://github.com/google-research/google-research/tree/master/mbpp)

Native output-head QAT updated 6,144 vocabulary rows over 320 steps. The Q8_0 forward pass used group-32 fake quantization with a straight-through gradient, followed by native Q8_0 packing. The matched PTQ and QAT files have the same size and preserve every other packed tensor. On 2,243 held-out positions, grouped teacher KL was 0.1696 for the original head, 0.1695 for PTQ and 0.1036 for QAT.

A matched control trained the same rows in floating point with the same seed, batches and objective, then packed once to native Q8_0. It reached 0.1035 grouped teacher KL at the same package size. This comparison isolates quantization during training within the output head.

The selected donor layout has 130 routed experts per layer and full lookup heads 2, 3, 13, 15. Its four-head trunk and lookup table occupy 20.246 GB. The FP16 expert adapter brings the measured package to 21.204 GB.

With the same four-slot, dual-GPU screen settings, median per-sequence decode throughput was 50.4 tokens/s for the bare REAP16 variant and 9.5 tokens/s with the repaired expert adapter.

The lookup experiment kept the original 192 expert IDs and full lookup heads 3 and 15. It restored the other 14 heads with smaller hash tables populated from unrelated training-token frequencies and copied the packed source rows. The REAP16 controls share their trunk and four lookup heads. The trained arm adds the published expert correction in FP16. [Exact REAP16 release](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-16GB-GGUF/tree/34541a95416402e67e5f066023e58fa60d5bc10a) · [Layerwise recovery paper](https://arxiv.org/abs/2611.20419)

The published Flash-Next TTF recipe trained the whole model with 96 GB GPU memory and about 221 GB of pinned host memory plus weights. Its released text package occupies 40.38 GB. The controlled QAT arm here uses the exact packed model's captured activations and trains the output head. [TTF training recipe](https://github.com/oguzeldereli/ttf-ternary/blob/main/docs/Q38.md) · [Published TTF checkpoint](https://huggingface.co/oguzeldereli/ttf-Qwen3.8-Flash-Next-GGUF)

## Candidate files on the GPU server

- `/home/repro/qwen-subbit-2026-11-23/recovery/candidates/reap16-eall-h4-f16/Qwen3.8-Flash-Next-16GB-REAP25-IQ2_XXS.gguf` with 13,045,640,480 bytes
- `/home/repro/qwen-subbit-2026-11-23/recovery/candidates/reap16-eall-h4-f16/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00002-of-00002.gguf` with 7,200,037,184 bytes
- `/home/repro/qwen-subbit-2026-11-23/recovery/candidates/reap16-eall-h4-f16/Qwen3.8-Flash-Next-16GB-REAP25-adapter.gguf` with 958,487,840 bytes

The complete inference command is in the selected run's gpu0/engine-argv.txt file. 
