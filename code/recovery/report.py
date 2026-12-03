"""Render the completed Flash-Next recovery campaign."""
import argparse
import csv
import json
from pathlib import Path


NAMES = {
    "sc117-hybrid-ple": "192 experts + hybrid PLE",
    "sc117-hybrid-ple-kd": "Hybrid PLE + trained head LoRA",
    "sc117-kd-r64": "192 experts + trained head LoRA",
    "sc117-ptq-q8-head": "192 experts + Q8_0 head, PTQ",
    "sc117-qat-q8-head": "192 experts + Q8_0 head, QAT",
    "sc117-float-kd-q8-head": "192 experts + float KD, packed Q8_0",
    "reap16-4head": "REAP16 + 4 lookup heads",
    "reap16-4head-recovery": "REAP16 + 4 lookup heads + expert repair",
}
METRICS = {
    "humaneval": "HumanEval",
    "humanevalplus": "HumanEval+",
    "gsm8k": "GSM8K",
    "gpqa_diamond": "GPQA Diamond, forced choice",
}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def score(value, count):
    return f"{value}/{count} ({100 * value / count:.1f}%)"


def stats_line(metric, current, prior, ci=False):
    size = current["n"]
    teacher = current["reference_passed"]
    past = prior["reference_passed"]
    passed = current["candidate_passed"]
    cells = [METRICS[metric], score(teacher, size), score(past, size), score(passed, size),
             f"{current['delta_pct_points']:+.1f} pp", f"{prior['delta_pct_points']:+.1f} pp"]
    if ci:
        low, high = current["bootstrap_95_pct_points"]
        cells.append(f"[{low:+.1f}, {high:+.1f}] pp")
    return "| " + " | ".join(cells) + " |"


def render(root):
    shortlist = read(root / "shortlist.json")
    name = shortlist[0]["proposal"]
    run = root / "runs" / name / "full"
    paired = read(run / "paired.json")
    artifact = read(run / "artifact.json")
    if not paired or not artifact:
        raise ValueError("The selected checkpoint has no completed full benchmark score")
    title = NAMES.get(name, name)
    lines = [
        "# Flash-Next quality recovery below 1 BPW", "",
        f"**{title}** won the fixed screen. Its complete text artifact uses "
        f"**{artifact['bytes'] / 1e9:.3f} GB at {artifact['effective_bpw']:.5f} effective BPW**. "
        "The budget counts all required GGUF shards, lookup tables and loaded adapters against the original 176.94B text-model elements.", "",
        "## Same public benchmarks", "",
        "| Benchmark | SC117 | Previous 0.951 BPW | Selected recovery | Δ vs SC117 | Δ vs previous | Paired 95% interval vs SC117 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for metric in METRICS:
        lines.append(stats_line(metric, paired["against_sc117"]["metrics"][metric],
                                paired["against_e192"]["metrics"][metric], ci=True))
    with (run / "responses.jsonl").open(encoding="utf-8", newline="\n") as recorded:
        responses = [json.loads(line) for line in recorded]
    if len(responses) != 618:
        raise ValueError("The final score requires all 618 generated answers")
    blank_code = sum(row["suite"] == "humanevalplus" and not row["response"].strip() for row in responses)
    placement = ("The selected full run used two independent workers with four slots each, one on each GPU. "
                 if (run / "gpu0/engine-env.json").is_file() else "")
    lines.extend([
        "", "Every run used one greedy draw, thinking disabled, four 4K FP16-KV slots per worker, and the pinned llama.cpp b12359 runtime. "
        + placement +
        "HumanEval and HumanEval+ share all 164 generated answers. GSM8K uses the same fixed 256 test prompts. "
        "GPQA uses all 198 questions with the same forced-choice grammar. The baseline scores are the saved matched SC117 and 192-expert generations. "
        "[EvalPlus](https://github.com/evalplus/evalplus) · [GSM8K](https://github.com/openai/grade-school-math) · "
        "[GPQA](https://github.com/openai/simple-evals/blob/main/gpqa_eval.py)", "",
        f"The selected run returned {blank_code} blank coding answers out of 164. The earlier 0.951 BPW run returned 68.", "",
        "### Items outside the selection screen", "",
        "| Benchmark | SC117 | Previous 0.951 BPW | Selected recovery | Δ vs SC117 | Δ vs previous |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for metric in ("humanevalplus", "gsm8k", "gpqa_diamond"):
        lines.append(stats_line(metric, paired["against_sc117"]["metrics-outside-screen"][metric],
                                paired["against_e192"]["metrics-outside-screen"][metric]))
    lines.extend([
        "", "## Autoresearch screen", "",
        "The fixed screen selected 24 coding, 24 math, and 32 science items by a deterministic hash of the stable IDs. "
        "Selection used the equal-weight mean of the three benchmark accuracies. Public evaluation items were excluded from training. "
        "The full-run scores above include every question and show the complement separately.", "",
        "| Variant | Effective BPW | HumanEval+ | GSM8K | GPQA | Selection mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    added = {entry["proposal"] for entry in shortlist}
    entries = list(shortlist)
    for variant in NAMES.keys() - added:
        directory = root / "runs" / variant / "screen"
        experiment = read(directory / "paired.json")
        measured = read(directory / "artifact.json")
        if experiment and measured:
            entries.append({"proposal": variant, "score": experiment["selection_quality"], "bytes": measured["bytes"]})
    for entry in sorted(entries, key=lambda row: (-row["score"], row["bytes"])):
        variant = entry["proposal"]
        results = read(root / "runs" / variant / "screen/paired.json")
        metrics = results["against_sc117"]["metrics"]
        table = [NAMES.get(variant, variant), f"{8 * entry['bytes'] / 176_943_899_520:.5f}"]
        table.extend(f"{metrics[key]['candidate_passed']}/{metrics[key]['n']}" for key in ("humanevalplus", "gsm8k", "gpqa_diamond"))
        table.append(f"{entry['score']:.1%}")
        lines.append("| " + " | ".join(table) + " |")

    journal = root / "results.tsv"
    if journal.is_file():
        with journal.open() as stream:
            failed = [row["proposal"] for row in csv.DictReader(stream, delimiter="\t") if row["outcome"] == "error"]
        if failed:
            lines.extend(["", "Unscored attempts recorded in the journal include " + ", ".join(sorted(set(failed))) + "."])

    lines.extend(["", "## Training and allocation", ""])
    kd = read(root / "candidates/sc117-kd-r64.metrics.json")
    if kd:
        before, after = kd["holdout_base"], kd["holdout_best"]
        lines.append(
            f"The rank-64 output LoRA used aligned SC117 top-64 probabilities, residual mass, and a next-token loss on "
            f"independent math and code continuations. On {kd['holdout_rows']:,} validation token positions, "
            f"held-out grouped teacher KL fell from {before['coarsened_kl_nats']:.4f} to {after['coarsened_kl_nats']:.4f} nats. "
            f"First-target KL went from {before['first_target_kl']:.4f} to {after['first_target_kl']:.4f}. "
            f"The serialized adapter adds {kd['adapter_bytes'] / 1e6:.2f} MB. "
            "[GSM8K training data](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) · "
            "[MBPP training examples](https://github.com/google-research/google-research/tree/master/mbpp)"
        )
        lines.append("")
    qat = read(root / "candidates/sc117-qat-q8-head/qat.json")
    if qat:
        kl = qat["heldout_kl_coarse_nats"]
        lines.append(
            f"Native output-head QAT updated {qat['train_rows']:,} vocabulary rows over {qat['steps']} steps. "
            f"The Q8_0 forward pass used group-32 fake quantization with a straight-through gradient, followed by native Q8_0 packing. "
            f"The matched PTQ and QAT files have the same size and preserve every other packed tensor. "
            f"On {qat['heldout_examples']:,} held-out positions, grouped teacher KL was "
            f"{kl['original']:.4f} for the original head, {kl['q8_0_ptq']:.4f} for PTQ and {kl['exported']:.4f} for QAT."
        )
        lines.append("")
    float_kd = read(root / "candidates/sc117-float-kd-q8-head/qat.json")
    if float_kd:
        final_kl = float_kd["heldout_kl_coarse_nats"]["exported"]
        lines.extend([
            f"A matched control trained the same rows in floating point with the same seed, batches and objective, "
            f"then packed once to native Q8_0. It reached {final_kl:.4f} grouped teacher KL at the same package size. "
            "This comparison isolates quantization during training within the output head.", "",
        ])
    donor = read(root / "candidates/reap16-eall-h4-f16/build.json")
    if donor:
        heads = ", ".join(map(str, donor["heads"]))
        lines.extend([
            f"The selected donor layout has {donor['expert_count']} routed experts per layer and full lookup heads {heads}. "
            f"Its four-head trunk and lookup table occupy {donor['without_adapter']['total_bytes'] / 1e9:.3f} GB. "
            f"The FP16 expert adapter brings the measured package to {donor['with_adapter']['total_bytes'] / 1e9:.3f} GB.", "",
        ])
    speeds = read(root / "screen-decode-timing.json")
    if speeds and {"reap16-4head", "reap16-4head-recovery"} <= speeds.keys():
        bare = speeds["reap16-4head"]["median_per_sequence_decode_tok_s"]
        repaired = speeds["reap16-4head-recovery"]["median_per_sequence_decode_tok_s"]
        lines.extend([
            f"With the same four-slot, dual-GPU screen settings, median per-sequence decode throughput was {bare:.1f} tokens/s "
            f"for the bare REAP16 variant and {repaired:.1f} tokens/s with the repaired expert adapter.", "",
        ])
    lines.extend([
        "The lookup experiment kept the original 192 expert IDs and full lookup heads 3 and 15. "
        "It restored the other 14 heads with smaller hash tables populated from unrelated training-token frequencies and copied the packed source rows. "
        "The REAP16 controls share their trunk and four lookup heads. The trained arm adds the published expert correction in FP16. "
        "[Exact REAP16 release](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-16GB-GGUF/tree/34541a95416402e67e5f066023e58fa60d5bc10a) · "
        "[Layerwise recovery paper](https://arxiv.org/abs/2611.20419)", "",
        "The published Flash-Next TTF recipe trained the whole model with 96 GB GPU memory and about 221 GB of pinned host memory plus weights. "
        "Its released text package occupies 40.38 GB. The controlled QAT arm here uses the exact packed model's captured activations and trains the output head. "
        "[TTF training recipe](https://github.com/oguzeldereli/ttf-ternary/blob/main/docs/Q38.md) · "
        "[Published TTF checkpoint](https://huggingface.co/oguzeldereli/ttf-Qwen3.8-Flash-Next-GGUF)", "",
        "## Candidate files on the GPU server", "",
    ])
    for entry in artifact["files"]:
        lines.append(f"- `{entry['file']}` with {entry['bytes']:,} bytes")
    argv = "gpu0/engine-argv.txt" if placement else "engine-argv.txt"
    lines.extend(["", f"The complete inference command is in the selected run's {argv} file. ", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(args.raw))


if __name__ == "__main__":
    main()
