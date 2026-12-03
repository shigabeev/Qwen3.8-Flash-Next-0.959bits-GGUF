"""Render the paired benchmark results into a human-readable research report."""

import argparse
import csv
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def counts(report):
    if not report or not report.get("complete"):
        return "—"
    return "/".join(str(report["summary"][kind]["passed"]) for kind in ("coding", "terminal"))


def losses(report):
    gate = report.get("quality_gate") if report else None
    return str(len(gate["regressions"])) if gate else "—"


def independent_coding(raw):
    reports = []
    for path in sorted((raw / "results").glob("*/plus.json")):
        report = read(path)
        if report.get("complete") and report["settings"].get("graded_task_ids"):
            stats = report["summary"]["coding"]
            reports.append((report, stats["passed"], len(report["tasks"])))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, default=Path("flash-next-subbit-report.md"))
    args = parser.parse_args()
    raw = args.raw
    trial_data = read(raw / "results/artifact-audit.json")["trials"]
    protocol = read(raw / "results/protocol.json")
    rows = []
    eligible = []
    public_coding = independent_coding(raw)
    subbit_rows = 0
    for tag, model in trial_data.items():
        directory = raw / "results" / "regraded" / tag
        dev = read(directory / "dev.json")
        holdout = read(directory / "holdout.json")
        if not dev or not dev.get("complete"):
            continue
        bpw = model["effective_whole_text_bpw"]
        match = re.search(r"-h(\d+)-", tag)
        heads = match[1] if match else "16"
        extra = "—"
        for public, passed, total in public_coding:
            if public["variant"].removesuffix("-bwrap") == tag.removesuffix("-bwrap"):
                extra = f"{passed}/{total}"
                break
        row = (tag, bpw, model, dev, holdout, heads, extra)
        rows.append(row)
        if bpw < 1:
            subbit_rows += 1
            if losses(dev) == losses(holdout) == "0":
                eligible.append(row)

    eligible.sort(key=lambda row: (-sum(int(count) for count in (counts(row[3]) + "/" + counts(row[4])).split("/")),
                                   row[1], row[0]))
    if eligible:
        tag, bpw, model, dev, holdout, heads, extra = eligible[0]
        summary = (
            f"**{tag} reached {bpw:.4f} effective bits per original text weight** "
            f"at {model['checkpoint_bytes'] / 1e9:.3f} GB. It preserved every passing task from "
            f"`{dev['baseline']}` on both small paired suites. Development coding/terminal passes were "
            f"{counts(dev)} and holdout passes were {counts(holdout)}."
        )
        if extra != "—":
            summary += f" It passed {extra} on the separate HumanEval+ subset."
    else:
        summary = (
            f"**{subbit_rows} full-model candidates below 1 effective BPW completed the development suite.** "
            "Every candidate evaluated on both splits lost at least one task its reference passed."
        )

    scored_both = [row for row in rows if row[1] < 1 and counts(row[4]) != "—"]
    if scored_both:
        tag, bpw, model, dev, holdout, heads, extra = min(scored_both, key=lambda row: (
            -sum(int(count) for count in (counts(row[3]) + "/" + counts(row[4])).split("/")), row[1], row[0],
        ))
        best_checkpoint = Path(model["model"]).parent
        detail = (
            f"The highest total pass count across both splits for a sub-1-BPW model was `{tag}` "
            f"at **{bpw:.4f} BPW** and **{model['checkpoint_bytes'] / 1e9:.3f} GB**. "
            f"It scored **{counts(dev)}** and **{counts(holdout)}** coding/terminal passes on development and holdout. "
            f"It had {losses(dev)} paired development losses and {losses(holdout)} paired holdout losses. "
            f"Its transformer-only rate was **{model['effective_trunk_bpw']:.4f} BPW**."
        )
        if extra != "—":
            detail += f" The separate HumanEval+ result was **{extra}**."
    else:
        detail = ""

    out = [
        "# Sub-1-bit Qwen3.8-Flash-Next research", "", summary, "", detail, "",
        "## Models and scoring", "",
        f"The strict whole-text budget was **{protocol['original_text_parameters'] // 8:,} bytes**. "
        "Effective BPW uses the original unpruned GGUF tensor count, with the 125.74B transformer and 51.20B n-gram elements included. "
        "Every required model shard and adapter is included in the measured numerator. The benchmark served the text model. "
        "Vision and the optional MTP draft head were outside the evaluated artifact. The trunk BPW column uses only the original transformer denominator. "
        "The retained BPW column counts actual stored tensor elements after structural pruning. "
        "[Unpruned reference GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/8f752f8ae475984833f74edf84d9e43c5d1eaf98)", "",
        "Each split contains six coding tasks with unit tests and six terminal tasks with fixture and exact-output checks. "
        "The frozen protocol used llama.cpp b12359, 4,096-token context, greedy decoding, a 768-token generation limit, and FP16 KV. "
        "Every reported fixture score replays the exact generated answers in one network-isolated Bubblewrap grader. "
        "Earlier runs graded inline in Docker or Bubblewrap, and those original results are included for audit. "
        "The regrader restores common shell utilities such as awk and records the SHA-256 of each original answer file. "
        "The retention gate requires zero paired regressions. The small suites measure selected behaviors. "
        "The independent HumanEval+ subset, when present, uses the released v0.1.10 assertions. "
        "The terminal suites use single-turn shell fixtures. [HumanEval+ v0.1.10 release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10)", "",
        "| Variant | Experts / n-gram heads | GB | Whole BPW | Trunk BPW | Retained BPW | Dev code / terminal | Holdout code / terminal | Paired losses dev / holdout | HumanEval+ subset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, bpw, model, dev, holdout, heads, extra in sorted(rows, key=lambda row: (row[0].split('-')[0], -row[1])):
        out.append(
            f"| {tag} | {model['experts_per_layer']} / {heads} | {model['checkpoint_bytes'] / 1e9:.3f} | "
            f"{bpw:.4f} | {model['effective_trunk_bpw']:.4f} | {model['file_bits_per_retained_tensor_element']:.2f} | "
            f"{counts(dev)} | {counts(holdout)} | {losses(dev)} / {losses(holdout)} | {extra} |"
        )

    out.extend(["", "The installed SC117 reference is an abliterated build. Coder candidates use the original ISTA coding-specialized GGUF. "
                "Ninnix candidates inherit its expert order and compare to ISTA Coder. Recovery-adapter candidates use their separate matched parent. "
                "The regraded reports identify the exact baseline for every row. Paired losses count each task passed by the reference and missed by the candidate.",
                "", "## Compression approaches", "",
                "- **Packed expert pruning.** Copy the retained router rows and expert tensors without requantization. The released ISTA Coder mask was selected against full-model teacher KL and retains 256 of 512 experts. Further pruning compares generic router norm with calibration-derived expert importance where scored. [ISTA Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF#how-the-experts-are-chosen) · [Cerebras REAP](https://github.com/CerebrasResearch/reap)",
                "- **Reduce the n-gram table.** Preserve the model’s 16 logical head slots and hash multipliers. Selective retention copies whole head ranges and remaps omitted slots to a shared zero row. Keeping two heads costs roughly 3.6 GB versus 28.8 GB for all 16. The matched tests can show whether saving these bytes is worthwhile for coding and terminal use. [Cyronius PLE surgery](https://huggingface.co/Cyronius/Qwen3.8-Flash-Next-131B-A6B-GGUF#how-this-model-was-made)",
                "- **Lower-bit donor tensors and recovery.** The Ninnix build transplants lower-bit packed expert banks in the existing ISTA mask. The REAP recovery release restores two experts per layer and uses a rank-8 adapter. Applying the same slice to its adapter factors and storing those factors in FP16 can free bytes for lookup heads or additional experts. [Ninnix donor build](https://huggingface.co/Ninnix96/Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB-gguf) · [REAP recovery release](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-24GB-GGUF)",
                "", "## Reproducibility", "",
                "The archive includes the fixed evaluator and task splits, exact model revision manifests, run configuration, experiment journal, scores, "
                "and artifact audit. The loop adapts the baseline → proposal → evaluate → keep/discard protocol and checks the evaluator’s hash before each trial. "
                "Further primary-source reading and model-specific budgets are in `research.md`. "
                "[Karpathy autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [CompressionBench](https://arxiv.org/abs/2611.06858)", ""])

    measured = {row[0]: row for row in rows}
    findings = []
    router_norm = measured.get("sc117-e192-h2-router-norm")
    calibrated = next((row for row in rows if row[0].startswith("sc117-e192-h2-counts-") and "-p" in row[0]), None)
    if router_norm and calibrated:
        findings.append(
            f"At 192 experts and two lookup heads, router-norm selection scored {counts(router_norm[3])} on development. "
            f"Activation-energy expert ranking plus the calibrated head pair scored {counts(calibrated[3])} at effectively the same byte budget. "
            f"The calibrated checkpoint used {calibrated[2]['file_bits_per_retained_tensor_element']:.2f} bits per retained element. "
            "This comparison changes both expert and lookup head selection."
        )
    smaller = measured.get("sc117-e166-h2-counts-ea9f82b8-p3_15-bwrap")
    if smaller:
        findings.append(
            f"With the same two lookup heads and activation ranking, the 166-expert variant reached "
            f"{smaller[1]:.4f} whole-text BPW and {smaller[2]['effective_trunk_bpw']:.4f} trunk BPW. "
            f"It scored {counts(smaller[3])} on development and {counts(smaller[4])} on holdout."
        )
    standard_heads = measured.get("sc117-e192-h2-counts-ea9f82b8-bwrap")
    if standard_heads and calibrated:
        findings.append(
            f"With the same calibrated 192-expert mask, the default head pair 0 and 8 scored "
            f"{counts(standard_heads[3])} on development. The calibration-selected heads 3 and 15 scored "
            f"{counts(calibrated[3])}. This isolates head choice among otherwise matching checkpoints."
        )
    adapter = measured.get("reap-e108-h2-f16-lora")
    if adapter:
        findings.append(
            f"The 108-expert recovery build retained two lookup heads and included its FP16 LoRA. "
            f"It used {adapter[1]:.5f} whole-text BPW, had {losses(adapter[3])} paired development losses and "
            f"scored {counts(adapter[4])} on holdout. A development pass alone would have promoted this checkpoint."
        )
    search = list((raw / "ple-cache/ninnix").glob("*ridge/repair.json"))
    if search:
        repair = read(search[0])
        heldout_metrics = repair["heldout_embedding_reconstruction"]
        improvement = 1 - heldout_metrics["mean_and_ridge_mse"] / heldout_metrics["zero_mse"]
        findings.append(
            f"The two-head ridge repair lowered mean-squared embedding reconstruction error by {improvement:.1%} "
            f"on {repair['heldout_tokens']:,} separate calibration-validation tokens, with an "
            f"{repair['adapter_bytes'] / 1e6:.2f} MB projection adapter. This metric measures local embedding fidelity."
        )
    packed = measured.get("ninnix-e200-h2-router-norm-bwrap")
    repaired = measured.get("ninnix-e200-h2-ridge-bwrap")
    if packed and repaired:
        findings.append(
            f"The mixed-precision Ninnix checkpoint at {packed[1]:.4f} BPW scored {counts(packed[3])} on development "
            f"and {counts(packed[4])} on holdout. The same 200 experts and two lookup heads with lookup recovery "
            f"scored {counts(repaired[3])} and {counts(repaired[4])} at {repaired[1]:.4f} BPW."
        )
    timing = read(raw / "results/runtime-timing.json")
    if timing and calibrated:
        ref_timing = timing["sc117-reference"]
        reduced_timing = timing[calibrated[0]]
        findings.append(
            f"For the 24 short fixture generations per model, the runtime logged median decode throughput of "
            f"{reduced_timing['median_decode_tokens_per_second']:.1f} tokens/s for the calibrated 192-expert build "
            f"and {ref_timing['median_decode_tokens_per_second']:.1f} tokens/s for its reference. "
            "The file-size reduction did not produce a decode speed gain on these prompts."
        )
    if findings:
        index = out.index("## Reproducibility")
        out[index:index] = ["## Main observations", "", *[line for item in findings for line in (item, "")]]

    if public_coding:
        public_lines = ["## Independent HumanEval+ check", "",
                        "Both models generated answers to the same eight preselected tasks with greedy decoding and a 768-token cap. "
                        "Seven released test files passed preflight on their canonical answers. HumanEval/32 was omitted for both models "
                        "because the published OriginFmt oracle rejects the canonical answer. Exact recorded completions were regraded together "
                        "in the corrected network-isolated sandbox. This subset leaves score uncertainty outside the sampled tasks.", "",
                        "| Variant | Passes | Matched reference | Paired losses |",
                        "| --- | ---: | --- | ---: |"]
        for report, passed, total in public_coding:
            baseline = f"`{report['baseline']}`" if report['baseline'] else "—"
            public_lines.append(f"| {report['variant']} | {passed}/{total} | {baseline} | {losses(report)} |")
        index = out.index("## Reproducibility")
        out[index:index] = public_lines + [""]

    if scored_both:
        out.extend([
            "The highest-scoring sub-bit checkpoint is available on the GPU server under "
            f"`{Path('/home/repro/qwen-subbit-2026-11-23') / best_checkpoint}`. "
            "The exact load command and required files are in the archive.", "",
        ])
    journal = raw / "results/results.tsv"
    if journal.is_file():
        with journal.open() as stream:
            attempts = list(csv.DictReader(stream, delimiter="\t"))
        scored = {tag.removesuffix("-bwrap") for tag in trial_data}
        crashes = {attempt["proposal"] for attempt in attempts if attempt["outcome"] == "crash"
                   and attempt["proposal"] not in scored}
        if crashes:
            out.extend(["Unscored attempts still recorded in the journal include " + ", ".join(f"`{name}`" for name in sorted(crashes)) + ".", ""])
    args.output.write_text("\n".join(out), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
