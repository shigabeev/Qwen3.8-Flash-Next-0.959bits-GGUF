"""Autoresearch-style compression trials with versioned proposals and a frozen evaluator."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
ORIGINAL_TEXT_PARAMS = 176_943_899_520
AUTORESEARCH_COMMIT = "228791fb499afffb54b46200aca536f79142f117"
INSTALLED_REFERENCE = Path("/var/tmp/codex-qwen38-1000/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ2_XS-00001-of-00002.gguf")
PROPOSALS = {
    "sc117": [(192, 2), (256, 0), (160, 4)],
    "coder": [(256, 2), (128, 2), (96, 4), (160, 0)],
    "ninnix": [(256, 0), (192, 2), (128, 4), (160, 2)],
}


def run_python(script, *args, log, timeout=1800):
    with log.open("a") as stream:
        command = [sys.executable, "-u", str(ROOT / script), *(str(x) for x in args)]
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=timeout)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_source(family):
    if family == "sc117":
        return INSTALLED_REFERENCE
    manifest = Path("models") / family / "download.json"
    return Path(json.loads(manifest.read_text())["files"][0]["path"])


def second_shard(source):
    return source.with_name(source.name.replace("-00001-of-00002", "-00002-of-00002"))


def build(family, source, tag, keep, heads, scores, strategy, head_ids):
    directory = Path("candidates") / tag
    if (directory / source.name).is_file() and (directory / second_shard(source).name).is_file():
        return directory / source.name
    head_label = "-".join(map(str, head_ids)) if head_ids is not None else f"{heads}heads"
    reduction = Path("ple-cache") / family / head_label
    reduction.mkdir(parents=True, exist_ok=True)
    ple = reduction / second_shard(source).name
    metadata = reduction / "ple.json"
    log = Path("results") / f"{tag}-build.log"
    if not (ple.is_file() and metadata.is_file()):
        head_arguments = ["--head-ids", ",".join(map(str, head_ids))] if head_ids else ["--heads", heads]
        run_python("ple.py", "--input", second_shard(source), "--model", source, *head_arguments,
                   "--output", ple, "--metadata-output", metadata, log=log)
    arguments = ["--input", source, "--output", directory, "--keep", keep, "--method", strategy,
                 "--metadata-overrides", metadata, "--peer-override", ple]
    if scores:
        arguments += ["--scores", scores]
    run_python("prune.py", *arguments, log=log)
    if not (directory / source.name).is_file():
        raise FileNotFoundError(directory / source.name)
    return directory / source.name


def journal_row(file, data):
    columns = ("proposal", "family", "experts", "ple_heads", "ranker", "file_bytes", "effective_bpw",
               "coding_passed", "terminal_passed", "paired_regressions", "outcome", "detail")
    create_header = not file.is_file()
    with file.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter="\t")
        if create_header:
            writer.writeheader()
        writer.writerow(data)


def score(directory, suite):
    return json.loads((directory / f"{suite}.json").read_text())


def completed(directory, suite):
    return (directory / f"{suite}.json").is_file() and score(directory, suite).get("complete")


def trial(model, name, image, evaluator_hash, baseline=None, suites=("dev",)):
    if digest(ROOT / "eval.py") != evaluator_hash:
        raise RuntimeError("The evaluator changed after the experiment began")
    arguments = ["--name", name, "--model", model, "--image", image, "--suite", *suites]
    if baseline:
        arguments += ["--baseline", baseline]
    run_python("trial.py", *arguments, log=Path("results") / f"{name}-trial.log", timeout=2400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=tuple(PROPOSALS))
    parser.add_argument("--scores", type=Path, help="Optional imatrix-derived ranking JSON")
    parser.add_argument("--ranker", choices=("counts", "router-norm", "random"), default="router-norm")
    parser.add_argument("--image", default=Path("sandbox-image.txt"), type=Path)
    parser.add_argument("--only", nargs="+", help="Limits proposals to dimensions like 192:2")
    parser.add_argument("--ple-ranking", type=Path, help="Optional PLE calibration ranking JSON")
    parser.add_argument("--holdout", type=int, default=1, help="Number of top sub-1-BPW candidates to hold out")
    args = parser.parse_args()
    if args.ranker == "counts" and not args.scores:
        parser.error("Pass --scores with --ranker counts")
    image = args.image.read_text().strip()
    family = args.family
    source = get_source(family)
    results = Path("results")
    results.mkdir(exist_ok=True)
    fixed = results / "protocol.json"
    evaluator_hash = digest(ROOT / "eval.py")
    if fixed.is_file():
        if json.loads(fixed.read_text())["eval_sha256"] != evaluator_hash:
            raise RuntimeError("The existing journal uses a different evaluator")
    else:
        fixed.write_text(json.dumps({"upstream_autoresearch": AUTORESEARCH_COMMIT, "eval_sha256": evaluator_hash,
                                     "original_text_parameters": ORIGINAL_TEXT_PARAMS,
                                     "sandbox_image": image,
                                     "keep_rule": "zero paired regressions and strictly smaller checkpoint",
                                     "holdout_rule": "rank by development losses then both suites and bytes"}, indent=2) + "\n")
    reference_name = f"{family}-reference"
    reference = results / reference_name
    coder_reference = results / "coder-reference"
    comparison = coder_reference if family == "ninnix" and all(completed(coder_reference, suite) for suite in ("dev", "holdout")) else reference
    if comparison == reference and any(not completed(reference, suite) for suite in ("dev", "holdout")):
        trial(source, reference_name, image, evaluator_hash, suites=("dev", "holdout"))
    raw_reference_bytes = source.stat().st_size + second_shard(source).stat().st_size
    proposals = [tuple(map(int, dimensions.split(":"))) for dimensions in args.only] if args.only else PROPOSALS[family]
    rankings = json.loads(args.ple_ranking.read_text())["recommended_head_ids"] if args.ple_ranking else {}
    winner_pool = []
    table = results / "results.tsv"
    rank_signature = f"-{digest(args.scores)[:8]}" if args.scores else ""
    for keep, heads in proposals:
        head_ids = rankings.get(str(heads))
        head_signature = "-p" + "_".join(map(str, head_ids)) if head_ids else ""
        tag = f"{family}-e{keep}-h{heads}-{args.ranker}{rank_signature}{head_signature}"
        older = completed(results / tag, "dev")
        row = {"proposal": tag, "family": family, "experts": keep, "ple_heads": heads, "ranker": args.ranker}
        start = time.monotonic()
        print(f"Testing {tag}", flush=True)
        try:
            model = build(family, source, tag, keep, heads, args.scores, args.ranker, head_ids)
            size = model.stat().st_size + second_shard(model).stat().st_size
            bpw = 8 * size / ORIGINAL_TEXT_PARAMS
            row.update(file_bytes=size, effective_bpw=f"{bpw:.7f}")
            if not older:
                trial(model, tag, image, evaluator_hash, baseline=comparison)
            dev = score(results / tag, "dev")
            coding = dev["summary"]["coding"]["passed"]
            terminal = dev["summary"]["terminal"]["passed"]
            lost = len(dev["quality_gate"]["regressions"])
            outcome = "keep" if lost == 0 and size < raw_reference_bytes else "discard"
            row.update(coding_passed=coding, terminal_passed=terminal, paired_regressions=lost,
                       outcome=outcome, detail=f"dev vs {comparison.name}")
            if bpw < 1 and lost <= 3:
                winner_pool.append((lost, -min(coding, terminal), -coding - terminal, size, tag, model))
        except (FileNotFoundError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            row.update(outcome="crash", detail=f"{type(error).__name__}: {error}")
        if not older or row.get("outcome") == "crash":
            journal_row(table, row)
        print(f"{tag}: {row['outcome']} in {time.monotonic() - start:.1f}s", flush=True)
    for _, _, _, _, tag, model in sorted(winner_pool)[:args.holdout]:
        if not completed(results / tag, "holdout"):
            print(f"Scoring the locked holdout for {tag}", flush=True)
            trial(model, tag, image, evaluator_hash, baseline=comparison, suites=("holdout",))


if __name__ == "__main__":
    main()
