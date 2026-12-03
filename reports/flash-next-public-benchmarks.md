# Qwen3.8 Flash-Next sub-bit evaluation

A 21.027 GB Flash-Next text checkpoint at 0.951 effective BPW was compared with its 68.465 GB SC117 parent. The candidate uses activation-ranked pruning to 192 experts per layer and retains two n-gram lookup heads. Effective BPW counts all required checkpoint bytes against the original 176.94 billion text tensor elements, including lookup weights.

## Public benchmarks

| Benchmark | SC117 reference | 0.951 BPW | Change | Lost / gained | Paired 95% interval | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval | 157/164 (95.7%) | 78/164 (47.6%) | -48.2 pp | 80 / 1 | [-56.1, -40.2] pp | 6.78e-23 |
| HumanEval+ | 152/164 (92.7%) | 74/164 (45.1%) | -47.6 pp | 80 / 2 | [-55.5, -39.6] pp | 1.41e-21 |
| GPQA Diamond, forced choice | 100/198 (50.5%) | 53/198 (26.8%) | -23.7 pp | 69 / 22 | [-32.3, -14.6] pp | 8.19e-07 |
| GSM8K strict | 241/256 (94.1%) | 18/256 (7.0%) | -87.1 pp | 223 / 0 | [-91.0, -82.8] pp | 1.48e-67 |
| GSM8K flexible | 241/256 (94.1%) | 18/256 (7.0%) | -87.1 pp | 223 / 0 | [-91.0, -82.8] pp | 1.48e-67 |
| GPQA Diamond, free response | 75/198 (37.9%) | 22/198 (11.1%) | -26.8 pp | 68 / 15 | [-34.8, -18.7] pp | 3.2e-09 |

Lost means the reference passed and the candidate missed the item. Intervals come from 20,000 paired task bootstrap draws. The exact two-sided McNemar test compares lost and gained items. These intervals describe task-level uncertainty under this run's protocol. HumanEval and HumanEval+ share generations, and all p-values are unadjusted.

Every benchmark used one matched greedy draw, seed 217, disabled thinking, llama.cpp b12359, and a 4,096-token slot. The server ran four parallel slots with FP16 KV. The prompts and parsers below define the score and can differ from published leaderboard protocols.

- **HumanEval and HumanEval+.** All 164 function-generation tasks from the v0.1.10 native release. The prompt asks for a Python implementation and allows 1,024 tokens. The same response is evaluated against the base and expanded tests. Generated functions run in a network-isolated Bubblewrap namespace using the pinned EvalPlus code. [Dataset](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [Evaluator](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/__init__.py)
- **GPQA Diamond.** All 198 items with the first official simple-evals seed-0 option permutation. The free-response adaptation asks for one direct choice and allows 16 tokens. It exposed truncation in the reference and missing letters in the candidate. The follow-up applies the same llama.cpp grammar on both sides, allowing exactly Answer: A, B, C, or D, with the original prompts and options. This tests which answer the models select when the format is guaranteed. [OpenAI simple-evals GPQA implementation](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)
- **GSM8K.** A fixed, outcome-independent 256-item sample of the 1,319 test problems. The zero-shot prompt asks for brief work and a final #### marker, with a 768-token cap. Strict scoring requires a correct marked answer. Flexible scoring uses the last number when the marker is absent. [Original test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)

Reference had 5 coding responses that failed extraction or reached the grading wall timeout, including 0 blank coding responses, 76 unparsed GPQA choices, and 10 missing strict GSM8K answer markers. Generation reached the token cap on 5 coding, 76 GPQA, and 10 GSM8K responses.
Candidate had 82 coding responses that failed extraction or reached the grading wall timeout, including 68 blank coding responses, 110 unparsed GPQA choices, and 169 missing strict GSM8K answer markers. Generation reached the token cap on 7 coding, 1 GPQA, and 20 GSM8K responses.

## Repeat through the deployed single-slot router

A diagnostic follow-up selected 12 HumanEval+ items and 12 GSM8K items by SHA-256 of task ID, independent of earlier pass/fail outcomes. Both models received the same prompts again via the existing 64K Q8_0 KV presets with one slot. This small repeat checks whether the regression also appears outside the four-slot benchmark runtime.

| Benchmark | SC117 reference | 0.951 BPW |
| --- | ---: | ---: |
| HumanEval+ | 12/12 | 7/12 |
| GSM8K strict | 11/12 | 0/12 |

## VRAM

NVIDIA SMI measured the actual llama.cpp worker PID in MiB, converted here to GiB. The combined peak uses simultaneous samples. Board totals include other processes, including one using roughly 4.5 GiB on GPU 0. The 64K router uses a single slot and Q8_0 KV. The benchmark uses four 4K slots and FP16 KV. [NVIDIA SMI process memory](https://docs.nvidia.com/deploy/nvidia-smi/index.html#processes)

| Runtime | Phase | GPU 0 peak | GPU 1 peak | Worker total peak | Board total peak |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.951 BPW, router 64K | Loaded, idle | 8.41 | 10.52 | 18.93 | 23.44 |
| 0.951 BPW, router 64K | Short chat | 8.43 | 10.54 | 18.97 | 23.49 |
| 0.951 BPW, router 64K | Long prompt | 8.49 | 10.60 | 19.10 | 23.61 |
| SC117 reference, router 64K | Loaded, idle | 17.66 | 21.98 | 39.64 | 44.15 |
| SC117 reference, router 64K | Short chat | 17.68 | 21.98 | 39.66 | 44.18 |
| SC117 reference, router 64K | Long prompt | 17.74 | 22.06 | 39.80 | 44.32 |
| SC117 reference, benchmark | Loaded, idle | 18.19 | 20.85 | 39.04 | 43.56 |
| SC117 reference, benchmark | GPQA generation | 18.28 | 20.94 | 39.22 | 43.74 |
| SC117 reference, benchmark | HumanEval+ generation | 18.29 | 20.94 | 39.22 | 44.12 |
| SC117 reference, benchmark | GSM8K generation | 18.29 | 20.94 | 39.22 | 43.74 |
| 0.951 BPW, benchmark | Loaded, idle | 8.49 | 9.84 | 18.33 | 22.85 |
| 0.951 BPW, benchmark | GPQA generation | 8.58 | 9.93 | 18.51 | 23.03 |
| 0.951 BPW, benchmark | HumanEval+ generation | 8.58 | 9.93 | 18.51 | 23.03 |
| 0.951 BPW, benchmark | GSM8K generation | 8.58 | 9.93 | 18.51 | 23.03 |
| 0.951 BPW, single GPU 64K | Loaded, idle | 0.00 | 17.82 | 17.82 | 22.33 |
| 0.951 BPW, single GPU 64K | Short chat | 0.00 | 17.84 | 17.84 | 22.35 |
| 0.951 BPW, single GPU 64K | Long prompt | 0.00 | 17.91 | 17.91 | 22.42 |

## Inference

The flash-next-subbit alias is registered in qwen-auto.service and served by llama.cpp b12359. On the server, choose this model at the OpenAI-compatible base URL http://127.0.0.1:18085/v1. The router loads on demand and releases the worker's model allocations after five minutes of inactivity.

0.951 BPW, router 64K returned the exact short smoke-test phrase and processed a 18,936-token prompt through a llama.cpp router. The test load took 6.0 seconds.

SC117 reference, router 64K returned the exact short smoke-test phrase and processed a 18,936-token prompt through a llama.cpp router. The test load took 20.5 seconds.

0.951 BPW, single GPU 64K returned the exact short smoke-test phrase and processed a 18,936-token prompt through a llama.cpp router. The test load took 3.5 seconds.

[llama.cpp b12359 router and API](https://github.com/ggml-org/llama.cpp/blob/b12359/tools/server/README.md)
