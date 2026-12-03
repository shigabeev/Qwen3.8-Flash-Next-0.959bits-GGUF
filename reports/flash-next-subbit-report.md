# Sub-1-bit Qwen3.8-Flash-Next research

**11 full-model candidates below 1 effective BPW completed the development suite.** Every candidate evaluated on both splits lost at least one task its reference passed.

The highest total pass count across both splits for a sub-1-BPW model was `sc117-e192-h2-counts-ea9f82b8-p3_15` at **0.9507 BPW** and **21.027 GB**. It scored **6/3** and **6/6** coding/terminal passes on development and holdout. It had 2 paired development losses and 0 paired holdout losses. Its transformer-only rate was **1.1087 BPW**. The separate HumanEval+ result was **7/7**.

## Models and scoring

The strict whole-text budget was **22,117,987,440 bytes**. Effective BPW uses the original unpruned GGUF tensor count, with the 125.74B transformer and 51.20B n-gram elements included. Every required model shard and adapter is included in the measured numerator. The benchmark served the text model. Vision and the optional MTP draft head were outside the evaluated artifact. The trunk BPW column uses only the original transformer denominator. The retained BPW column counts actual stored tensor elements after structural pruning. [Unpruned reference GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/8f752f8ae475984833f74edf84d9e43c5d1eaf98)

Each split contains six coding tasks with unit tests and six terminal tasks with fixture and exact-output checks. The frozen protocol used llama.cpp b12359, 4,096-token context, greedy decoding, a 768-token generation limit, and FP16 KV. Every reported fixture score replays the exact generated answers in one network-isolated Bubblewrap grader. Earlier runs graded inline in Docker or Bubblewrap, and those original results are included for audit. The regrader restores common shell utilities such as awk and records the SHA-256 of each original answer file. The retention gate requires zero paired regressions. The small suites measure selected behaviors. The independent HumanEval+ subset, when present, uses the released v0.1.10 assertions. The terminal suites use single-turn shell fixtures. [HumanEval+ v0.1.10 release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)

| Variant | Experts / n-gram heads | GB | Whole BPW | Trunk BPW | Retained BPW | Dev code / terminal | Holdout code / terminal | Paired losses dev / holdout | HumanEval+ subset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| coder-reference | 256 / 16 | 58.409 | 2.6408 | 1.8837 | 4.01 | 6/4 | 6/5 | — / — | — |
| coder-reference-bwrap | 256 / 16 | 58.409 | 2.6408 | 1.8837 | 4.01 | 6/4 | 6/5 | — / — | — |
| coder-e256-h2-router-norm | 256 / 2 | 33.208 | 1.5014 | 1.8837 | 3.70 | 6/3 | — | 1 / — | — |
| coder-e128-h2-router-norm | 128 / 2 | 20.604 | 0.9315 | 1.0818 | 3.97 | 0/0 | 0/1 | 10 / 10 | — |
| ninnix-e200-h2-ridge-bwrap | 200 / 2 | 21.751 | 0.9834 | 1.1548 | 2.97 | 4/3 | 3/5 | 3 / 3 | — |
| ninnix-e200-h2-router-norm-bwrap | 200 / 2 | 21.739 | 0.9829 | 1.1541 | 2.97 | 3/4 | 5/5 | 3 / 1 | — |
| reap-recovery-reference | 130 / 16 | 51.004 | 2.3060 | 1.4127 | 4.68 | 3/2 | 6/3 | — / — | — |
| reap-e108-h2-f16-lora | 108 / 2 | 22.115 | 0.9999 | 1.1780 | 4.76 | 3/3 | 1/3 | 0 / 6 | — |
| reap-e130-h0-f16-lora | 130 / 0 | 21.246 | 0.9606 | 1.3517 | 4.71 | 1/2 | 1/3 | 2 / 6 | — |
| sc117-reference | 512 / 16 | 68.465 | 3.0955 | 2.5235 | 3.10 | 6/3 | 6/5 | — / — | 6/7 |
| sc117-reference-bwrap | 512 / 16 | 68.465 | 3.0955 | 2.5235 | 3.10 | 6/3 | 6/5 | — / — | 6/7 |
| sc117-e160-h4-router-norm | 160 / 4 | 22.403 | 1.0129 | 0.9673 | 3.23 | 0/0 | — | 9 / — | — |
| sc117-e206-h2-counts-ea9f82b8-p3_15-bwrap | 206 / 2 | 22.000 | 0.9947 | 1.1706 | 2.94 | 6/4 | 5/5 | 1 / 2 | — |
| sc117-e256-h0-router-norm | 256 / 0 | 21.875 | 0.9890 | 1.3917 | 2.68 | 1/0 | 0/0 | 8 / 11 | — |
| sc117-e192-h2-counts-ea9f82b8-p3_15 | 192 / 2 | 21.027 | 0.9507 | 1.1087 | 2.97 | 6/3 | 6/6 | 2 / 0 | 7/7 |
| sc117-e192-h2-counts-ea9f82b8-bwrap | 192 / 2 | 21.027 | 0.9507 | 1.1087 | 2.97 | 6/2 | — | 1 / — | — |
| sc117-e192-h2-router-norm | 192 / 2 | 21.027 | 0.9507 | 1.1087 | 2.97 | 0/0 | — | 9 / — | — |
| sc117-e166-h2-counts-ea9f82b8-p3_15-bwrap | 166 / 2 | 19.220 | 0.8690 | 0.9938 | 3.05 | 6/4 | 4/6 | 2 / 2 | — |

The installed SC117 reference is an abliterated build. Coder candidates use the original ISTA coding-specialized GGUF. Ninnix candidates inherit its expert order and compare to ISTA Coder. Recovery-adapter candidates use their separate matched parent. The regraded reports identify the exact baseline for every row. Paired losses count each task passed by the reference and missed by the candidate.

## Compression approaches

- **Packed expert pruning.** Copy the retained router rows and expert tensors without requantization. The released ISTA Coder mask was selected against full-model teacher KL and retains 256 of 512 experts. Further pruning compares generic router norm with calibration-derived expert importance where scored. [ISTA Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF#how-the-experts-are-chosen) · [Cerebras REAP](https://github.com/CerebrasResearch/reap)
- **Reduce the n-gram table.** Preserve the model’s 16 logical head slots and hash multipliers. Selective retention copies whole head ranges and remaps omitted slots to a shared zero row. Keeping two heads costs roughly 3.6 GB versus 28.8 GB for all 16. The matched tests can show whether saving these bytes is worthwhile for coding and terminal use. [Cyronius PLE surgery](https://huggingface.co/Cyronius/Qwen3.8-Flash-Next-131B-A6B-GGUF#how-this-model-was-made)
- **Lower-bit donor tensors and recovery.** The Ninnix build transplants lower-bit packed expert banks in the existing ISTA mask. The REAP recovery release restores two experts per layer and uses a rank-8 adapter. Applying the same slice to its adapter factors and storing those factors in FP16 can free bytes for lookup heads or additional experts. [Ninnix donor build](https://huggingface.co/Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf) · [REAP recovery release](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-24GB-GGUF)

## Main observations

At 192 experts and two lookup heads, router-norm selection scored 0/0 on development. Activation-energy expert ranking plus the calibrated head pair scored 6/3 at effectively the same byte budget. The calibrated checkpoint used 2.97 bits per retained element. This comparison changes both expert and lookup head selection.

With the same two lookup heads and activation ranking, the 166-expert variant reached 0.8690 whole-text BPW and 0.9938 trunk BPW. It scored 6/4 on development and 4/6 on holdout.

With the same calibrated 192-expert mask, the default head pair 0 and 8 scored 6/2 on development. The calibration-selected heads 3 and 15 scored 6/3. This isolates head choice among otherwise matching checkpoints.

The 108-expert recovery build retained two lookup heads and included its FP16 LoRA. It used 0.99988 whole-text BPW, had 0 paired development losses and scored 1/3 on holdout. A development pass alone would have promoted this checkpoint.

The two-head ridge repair lowered mean-squared embedding reconstruction error by 9.3% on 4,096 separate calibration-validation tokens, with an 11.47 MB projection adapter. This metric measures local embedding fidelity.

The mixed-precision Ninnix checkpoint at 0.9829 BPW scored 3/4 on development and 5/5 on holdout. The same 200 experts and two lookup heads with lookup recovery scored 4/3 and 3/5 at 0.9834 BPW.

For the 24 short fixture generations per model, the runtime logged median decode throughput of 92.9 tokens/s for the calibrated 192-expert build and 94.3 tokens/s for its reference. The file-size reduction did not produce a decode speed gain on these prompts.

## Independent HumanEval+ check

Both models generated answers to the same eight preselected tasks with greedy decoding and a 768-token cap. Seven released test files passed preflight on their canonical answers. HumanEval/32 was omitted for both models because the published OriginFmt oracle rejects the canonical answer. Exact recorded completions were regraded together in the corrected network-isolated sandbox. This subset leaves score uncertainty outside the sampled tasks.

| Variant | Passes | Matched reference | Paired losses |
| --- | ---: | --- | ---: |
| sc117-e192-h2-counts-ea9f82b8-p3_15-bwrap | 7/7 | `sc117-reference-bwrap` | 0 |
| sc117-reference-bwrap | 6/7 | — | — |

## Reproducibility

The archive includes the fixed evaluator and task splits, exact model revision manifests, run configuration, experiment journal, scores, and artifact audit. The loop adapts the baseline → proposal → evaluate → keep/discard protocol and checks the evaluator’s hash before each trial. Further primary-source reading and model-specific budgets are in `research.md`. [Karpathy autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [CompressionBench](https://arxiv.org/abs/2611.06858)

The highest-scoring sub-bit checkpoint is available on the GPU server under `/home/repro/qwen-subbit-2026-11-23/candidates/sc117-e192-h2-counts-ea9f82b8-p3_15`. The exact load command and required files are in the archive.

Unscored attempts still recorded in the journal include `coder-e96-h4-router-norm`, `ninnix-e152-h4-router-norm`, `ninnix-e160-h2-router-norm`, `ninnix-e256-h0-router-norm`.
