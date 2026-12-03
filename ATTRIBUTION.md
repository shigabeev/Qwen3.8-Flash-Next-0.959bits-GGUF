# Reproduction sources

The selected checkpoint contains Qwen3.8-Flash-Next model material. The Qwen Community License and release notices are next to the checkpoint in the Hugging Face release directory.

- HumanEval was released by OpenAI and the HumanEval+ tests and evaluator are from EvalPlus. The combined archive includes the original MIT license texts. The task files add the matched one-turn generation prompt. [HumanEval](https://github.com/openai/human-eval) · [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)
- GSM8K is from OpenAI under the MIT License. The task file selects 256 rows from the official test split and adds a shared prompt and per-item response cap. [GSM8K source and license](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)
- GPQA Diamond is from David Rein and collaborators under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The preparation script reconstructs the task file locally. This repository publishes task IDs, grades and forced-choice predictions. [GPQA source and authors](https://github.com/idavidrein/gpqa) · [OpenAI simple-evals preparation](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)
- The pinned llama.cpp C headers are covered by the included MIT License. The Linux x86-64 psutil wheel and extracted package include their license. [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/b12359) · [psutil](https://github.com/giampaolo/psutil)
- The compression campaign uses Karpathy's autoresearch experiment method and records the commit used for the implementation. [Autoresearch](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117)
