# Qwen3.8 Flash-Next · 0.959 effective bits per weight

**0.959 effective bits per weight · 21.2 GB download · 14.29 GiB peak worker VRAM on one RTX 4090**

Run a text-only build of Qwen’s **125B-core, 6B-active Flash-Next MoE** on one RTX 4090 with CUDA llama.cpp. It decoded a short request at **23 tok/s** and passed **137 of 164 HumanEval+ tasks (83.5%)**, compared with **152 of 164 (92.7%)** for the 68.47 GB unpruned SC117 IQ2_XS reference on the same test. [Qwen architecture](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#model-overview) · [Raw one-GPU run](reports/one-4090-smoke.json) · [Matched results](reports/flash-next-subbit-recovery-report.md)

[Run locally](#run-locally) · [Quality and trade-offs](#quality-and-trade-offs) · [Reproduce the results](REPRODUCE.md) · [Download GGUF weights on Hugging Face](https://huggingface.co/frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF)

![Qwen3.8 Flash-Next on one RTX 4090. 14.29 GiB of peak worker VRAM, 21.2 GB download and 0.959 effective bits per weight. HumanEval+ scores of 83.5% for this build and 92.7% for the SC117 IQ2_XS reference.](assets/flash-next-21gb.png)

## Quality and trade-offs

| Benchmark | **This build · 21.2 GB** | Unpruned SC117 IQ2_XS · 68.47 GB | Difference |
| --- | ---: | ---: | ---: |
| HumanEval | **144/164 (87.8%)** | 157/164 (95.7%) | −7.9 pp |
| HumanEval+ | **137/164 (83.5%)** | 152/164 (92.7%) | −9.1 pp |
| GSM8K · fixed test subset | **156/256 (60.9%)** | 241/256 (94.1%) | −33.2 pp |
| GPQA Diamond · forced choice | **47/198 (23.7%)** | 100/198 (50.5%) | −26.8 pp |

Both builds used the same prompts, one greedy draw per task, and thinking disabled. HumanEval and HumanEval+ test short Python functions and share the same 164 generations. GPQA accuracy was around the 25% chance rate under the four-choice protocol. Terminal agents, repository-wide edits, tool calling, vision, and long-context quality are outside this evaluation. The report includes paired confidence intervals and results on tasks outside the candidate-selection screen. [Protocol and raw results](REPRODUCE.md) · [Full report](reports/flash-next-subbit-recovery-report.md)

The matched comparator is SC117’s unpruned, abliterated IQ2_XS quant. A separate evaluation of an unabliterated Q8_0 Flash-Next build reported **95.1% HumanEval+** in a separate EvalPlus harness and runtime. The full-precision Qwen checkpoint was outside our matched evaluation. [SC117 files](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/tree/90a3350cd800ec1fe0d1660a38414ad9e985782f/IQ2_XS) · [Independent Q8_0 evaluation](https://github.com/daimonionnn/rtxpro6000-llm-toolkit/blob/main/qwen3.8-flash-next/docs/results.md#code-humaneval-and-mbpp)

## Run locally

The [launch script](run.sh) loads the three GGUFs and starts an OpenAI-compatible server. Tested on **Linux x86-64 with one RTX 4090 and CUDA llama.cpp b12359** at `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`. The lookup table is memory-mapped from disk. [Pinned llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12359)

| What to expect on the tested setup | Measurement |
| --- | ---: |
| One RTX 4090, peak worker VRAM | **14.29 GiB** |
| Context allocation | Four 4,096-token slots, 16,384 total |
| Short interactive request, one slot active | **23.0 decode tok/s** |
| HumanEval+ under benchmark load | **9.0 decode tok/s** median per sequence across 164 requests |
| Complete download | **21.2 GB** (19.75 GiB) |
| Peak sampled host process RSS | 12.45 GiB at startup, 1.26 GiB during the short request |

The smoke run sampled worker memory at 250 ms intervals. RSS includes mapped pages resident in the worker and excludes cache outside its mappings. The full benchmark suite ran one independent worker per GPU, four slots each, to finish faster. The table describes the measured RTX 4090 configuration. [Smoke measurements](reports/one-4090-smoke.json) · [Run settings and raw outputs](REPRODUCE.md)

<details>
<summary>Build the pinned llama.cpp server on Linux with the CUDA toolkit</summary>

```bash
git clone --branch b12359 --depth 1 https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server --parallel 6
export LLAMA_SERVER="$PWD/llama.cpp/build/bin/llama-server"
```

[llama.cpp CUDA build instructions](https://github.com/ggml-org/llama.cpp/blob/b12359/docs/build.md#cuda)

</details>

With the pinned `llama-server` available on your PATH or set in `LLAMA_SERVER`, download the release from Hugging Face and launch the model.

```bash
hf download frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF --local-dir flash-next-0.959bits
cd flash-next-0.959bits
python3 verify_release.py --scope checkpoint
CUDA_VISIBLE_DEVICES=0 bash run.sh
```

Open [the local web UI](http://127.0.0.1:18086) or send a request from another terminal.

```bash
curl -fsS http://127.0.0.1:18086/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"candidate","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"seed":217,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

All three files are required for one inference configuration.

| Required file | Role | Size |
| --- | --- | ---: |
| [trunk.gguf](https://huggingface.co/frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF/blob/main/checkpoint/trunk.gguf) | Mixed-precision model trunk with 130 routed experts per layer (`-m`) | 13.05 GB |
| [ple-lookup.gguf](https://huggingface.co/frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF/blob/main/checkpoint/ple-lookup.gguf) | Four-head IQ4_NL n-gram lookup table (`--ple`) | 7.20 GB |
| [expert-repair-lora.gguf](https://huggingface.co/frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF/blob/main/checkpoint/expert-repair-lora.gguf) | Rank-8 FP16 expert repair adapter (`--lora-scaled`, scale 1) | 0.96 GB |

[Exact inference flags](REPRODUCE.md#inference-with-the-release-files)

## How this gets below one effective bit

The complete package is 21,204,165,504 bytes. Multiply by eight and divide by **176,943,899,520 elements in the original text model**, including its lookup tensor. That gives **0.959 effective BPW**. The release prunes experts and lookup entries and stores the remaining tensors in mixed precision, averaging **3.47 bits per stored element**, including GGUF overhead.

The trunk comes from anik-jha’s REAP checkpoint with 130 routed experts per layer. This build keeps four of 16 lookup heads and uses the donor’s rank-8 expert-repair adapter in FP16. [Pinned REAP donor](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-16GB-GGUF/tree/34541a95416402e67e5f066023e58fa60d5bc10a) · [File manifest](release-manifest.json)

## Reproduce or report a result

The [reproduction guide](REPRODUCE.md) covers rebuilding the exact GGUF files, regenerating responses, and replaying the scores without a GPU. The [bundle](reports/flash-next-reproduction.zip) includes the code, test inputs where redistributable, all 618 winning outputs, and item-level grades.

If you try it, share your GPU, host RAM, context, speed and peak VRAM in [Community](https://huggingface.co/frappuccino/Qwen3.8-Flash-Next-0.959bits-GGUF/discussions). A task that failed and the prompt that reproduces it are especially helpful.

Weights are distributed under the [Qwen Community License 1.0](LICENSE). [Source credits and benchmark licenses](ATTRIBUTION.md)
