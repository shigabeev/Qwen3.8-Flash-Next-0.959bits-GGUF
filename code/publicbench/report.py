"""Render the public paired benchmark and VRAM evidence."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


NAMES = {
    "humaneval": "HumanEval", "humanevalplus": "HumanEval+", "gpqa_diamond_forced": "GPQA Diamond, forced choice",
    "gsm8k": "GSM8K strict", "gsm8k_flexible": "GSM8K flexible",
    "gpqa_diamond": "GPQA Diamond, free response",
}
LABELS = {
    "loaded_idle": "Loaded, idle", "generating_humanevalplus": "HumanEval+ generation",
    "generating_gsm8k": "GSM8K generation", "generating_gpqa-diamond": "GPQA generation",
    "short_generation": "Short chat", "long_generation": "Long prompt",
}
SERVICE = {
    "deploy-64k-retry": "0.951 BPW, router 64K", "reference-64k": "SC117 reference, router 64K",
    "bench-reference": "SC117 reference, benchmark", "bench-candidate": "0.951 BPW, benchmark",
    "single-gpu-64k": "0.951 BPW, single GPU 64K",
}


def read(file):
    return json.loads(file.read_text())


def accuracy(passed, total):
    return f"{passed}/{total} ({100 * passed / total:.1f}%)"


def format_memory(phase):
    devices = sorted(phase["devices"].values(), key=lambda device: device["index"])
    if phase["all_gpus_target"]["peak_mib"] is None:
        return None
    numeric = [device["target"]["peak_mib"] for device in devices]
    numeric.append(phase["all_gpus_target"]["peak_mib"])
    numeric.append(phase["all_gpus_global"]["peak_mib"])
    return [f"{value / 1024:.2f}" if value is not None else "—" for value in numeric]


def grade_diagnostics(raw):
    lines = []
    for role in ("reference", "candidate"):
        directory = raw / f"bench-{role}"
        grade = read(directory / "grades.json")
        responses = directory / "responses.jsonl"
        if sha256(responses.read_bytes()).hexdigest() != grade["responses_sha256"]:
            raise ValueError(f"Responses changed after grading {role}")
        generated = list(map(json.loads, responses.read_text().splitlines()))
        blank_code = sum(row["suite"] == "humanevalplus" and not row["response"].strip() for row in generated)
        groups = {name: [row for row in grade["tasks"] if row["suite"] == name]
                  for name in ("humanevalplus", "gpqa_diamond", "gsm8k")}
        coding_errors = sum("error" in row for row in groups["humanevalplus"])
        gpqa_unparsed = sum(row["observed"] is None for row in groups["gpqa_diamond"])
        unmarked_math = sum(row["marked"] is None for row in groups["gsm8k"])
        truncated = [sum(row["finish_reason"] == "length" for row in group) for group in groups.values()]
        lines.append(
            f"{role.capitalize()} had {coding_errors} coding responses that failed extraction or reached the grading wall timeout, "
            f"including {blank_code} blank coding responses, "
            f"{gpqa_unparsed} unparsed GPQA choices, and {unmarked_math} missing strict GSM8K answer markers. "
            f"Generation reached the token cap on {truncated[0]} coding, {truncated[1]} GPQA, and {truncated[2]} GSM8K responses."
        )
    return lines


def render(raw):
    paired = read(raw / "paired.json")["metrics"]
    forced = raw / "gpqa-forced/paired.json"
    if forced.is_file():
        paired["gpqa_diamond_forced"] = read(forced)["metrics"]["gpqa_diamond"]
    text = [
        "# Qwen3.8 Flash-Next sub-bit evaluation", "",
        "A 21.027 GB Flash-Next text checkpoint at 0.951 effective BPW was compared with its 68.465 GB SC117 parent. "
        "The candidate uses activation-ranked pruning to 192 experts per layer and retains two n-gram lookup heads. "
        "Effective BPW counts all required checkpoint bytes against the original 176.94 billion text tensor elements, including lookup weights.", "",
        "## Public benchmarks", "",
        "| Benchmark | SC117 reference | 0.951 BPW | Change | Lost / gained | Paired 95% interval | Exact p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for benchmark, label in NAMES.items():
        score = paired.get(benchmark)
        if not score:
            continue
        n = score["n"]
        low, high = score["bootstrap_95_pct_points"]
        text.append(
            f"| {label} | {accuracy(score['reference_passed'], n)} | {accuracy(score['candidate_passed'], n)} | "
            f"{score['delta_pct_points']:+.1f} pp | {score['lost']} / {score['gained']} | [{low:+.1f}, {high:+.1f}] pp | "
            f"{score['exact_mcnemar_p']:.3g} |"
        )
    text.extend(["",
        "Lost means the reference passed and the candidate missed the item. Intervals come from 20,000 paired task bootstrap draws. "
        "The exact two-sided McNemar test compares lost and gained items. These intervals describe task-level uncertainty under this run's protocol. "
        "HumanEval and HumanEval+ share generations, and all p-values are unadjusted.", "",
        "Every benchmark used one matched greedy draw, seed 217, disabled thinking, llama.cpp b12359, and a 4,096-token slot. "
        "The server ran four parallel slots with FP16 KV. The prompts and parsers below define the score and can differ from published leaderboard protocols.", "",
        "- **HumanEval and HumanEval+.** All 164 function-generation tasks from the v0.1.10 native release. "
        "The prompt asks for a Python implementation and allows 1,024 tokens. The same response is evaluated against the base and expanded tests. "
        "Generated functions run in a network-isolated Bubblewrap namespace using the pinned EvalPlus code. "
        "[Dataset](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · "
        "[Evaluator](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/__init__.py)",
        "- **GPQA Diamond.** All 198 items with the first official simple-evals seed-0 option permutation. "
        "The free-response adaptation asks for one direct choice and allows 16 tokens. It exposed truncation in the reference and missing letters in the candidate. "
        "The follow-up applies the same llama.cpp grammar on both sides, allowing exactly Answer: A, B, C, or D, with the original prompts and options. "
        "This tests which answer the models select when the format is guaranteed. "
        "[OpenAI simple-evals GPQA implementation](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)",
        "- **GSM8K.** A fixed, outcome-independent 256-item sample of the 1,319 test problems. "
        "The zero-shot prompt asks for brief work and a final #### marker, with a 768-token cap. Strict scoring requires a correct marked answer. "
        "Flexible scoring uses the last number when the marker is absent. "
        "[Original test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)",
        "", *grade_diagnostics(raw), "",
    ])
    sanity = raw / "deployment-sanity/paired.json"
    if sanity.is_file():
        scores = read(sanity)["metrics"]
        text.extend([
            "## Repeat through the deployed single-slot router", "",
            "A diagnostic follow-up selected 12 HumanEval+ items and 12 GSM8K items by SHA-256 of task ID, independent of earlier pass/fail outcomes. "
            "Both models received the same prompts again via the existing 64K Q8_0 KV presets with one slot. "
            "This small repeat checks whether the regression also appears outside the four-slot benchmark runtime.", "",
            "| Benchmark | SC117 reference | 0.951 BPW |", "| --- | ---: | ---: |",
        ])
        for name in ("humanevalplus", "gsm8k"):
            score = scores[name]
            text.append(f"| {NAMES[name]} | {score['reference_passed']}/{score['n']} | {score['candidate_passed']}/{score['n']} |")
        text.append("")
    text.extend([
        "## VRAM", "",
        "NVIDIA SMI measured the actual llama.cpp worker PID in MiB, converted here to GiB. "
        "The combined peak uses simultaneous samples. Board totals include other processes, including one using roughly 4.5 GiB on GPU 0. "
        "The 64K router uses a single slot and Q8_0 KV. The benchmark uses four 4K slots and FP16 KV. "
        "[NVIDIA SMI process memory](https://docs.nvidia.com/deploy/nvidia-smi/index.html#processes)", "",
        "| Runtime | Phase | GPU 0 peak | GPU 1 peak | Worker total peak | Board total peak |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for directory, label in SERVICE.items():
        memory_path = raw / directory / "vram.json"
        if not memory_path.is_file():
            continue
        memory = read(memory_path)
        for phase in memory["phases"]:
            name = LABELS.get(phase["phase"])
            observed = format_memory(phase)
            if name and observed:
                text.append("| " + " | ".join([label, name, *observed]) + " |")
    text.extend(["", "## Inference", "",
        "The flash-next-subbit alias is registered in qwen-auto.service and served by llama.cpp b12359. "
        "On the server, choose this model at the OpenAI-compatible base URL http://127.0.0.1:18085/v1. "
        "The router loads on demand and releases the worker's model allocations after five minutes of inactivity.", "",
    ])
    for directory in ("deploy-64k-retry", "reference-64k", "single-gpu-64k"):
        path = raw / directory / "profile.json"
        if path.is_file():
            run = read(path)
            usage = run["long"].get("usage", {})
            text.append(f"{SERVICE[directory]} returned the exact short smoke-test phrase and processed a "
                        f"{usage.get('prompt_tokens', 0):,}-token prompt through a llama.cpp router. "
                        f"The test load took {run['load_seconds']:.1f} seconds.")
            text.append("")
    text.extend([
        "[llama.cpp b12359 router and API](https://github.com/ggml-org/llama.cpp/blob/b12359/tools/server/README.md)",
        "",
    ])
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(args.raw), encoding="utf-8")


if __name__ == "__main__":
    main()
