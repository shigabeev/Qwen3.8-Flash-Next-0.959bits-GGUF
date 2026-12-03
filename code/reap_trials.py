"""Measure a published recovery adapter with reduced PLE and sliced experts."""

import json
from pathlib import Path
import subprocess

from loop import INSTALLED_REFERENCE, ORIGINAL_TEXT_PARAMS, journal_row, run_python, score, second_shard


def trial(name, model, ple, adapter, image, *suites, reference=None):
    args = ["--name", name, "--model", model, "--ple", ple, "--lora", adapter, "--image", image,
            "--suite", *suites]
    if reference:
        args += ["--baseline", reference]
    run_python("trial.py", *args, log=Path("results") / f"{name}-trial.log", timeout=2400)


def main():
    inputs = json.loads(Path("models/reap/download.json").read_text())["files"]
    model, adapter = (Path(file["path"]) for file in inputs)
    source_ple = second_shard(INSTALLED_REFERENCE)
    reference_name = "reap-recovery-reference"
    reference = Path("results") / reference_name
    image = Path("sandbox-image.txt").read_text().strip()
    if not (reference / "holdout.json").is_file():
        trial(reference_name, model, source_ple, adapter, image, "dev", "holdout")

    for experts, heads in ((130, 0), (108, 2)):
        name = f"reap-e{experts}-h{heads}-f16-lora"
        result = Path("results") / name
        row = {"proposal": name, "family": "reap", "experts": experts, "ple_heads": heads, "ranker": "router-norm"}
        if (result / "holdout.json").is_file():
            continue
        print(f"Testing {name}", flush=True)
        root = Path("ple-cache") / "reap" / f"{heads}heads"
        root.mkdir(parents=True, exist_ok=True)
        reduced_ple, metadata = root / "ple.gguf", root / "ple.json"
        out = Path("candidates") / name
        log = Path("results") / f"{name}-build.log"
        try:
            if not (reduced_ple.is_file() and metadata.is_file()):
                run_python("ple.py", "--input", source_ple, "--model", model, "--heads", heads,
                           "--output", reduced_ple, "--metadata-output", metadata, log=log)
            if not (out / model.name).is_file():
                run_python("prune.py", "--input", model, "--external-ple", source_ple, "--peer-override", reduced_ple,
                           "--metadata-overrides", metadata, "--adapter", adapter, "--adapter-f16", "--keep", experts,
                           "--output", out, log=log)
            parts = out / model.name, out / source_ple.name, out / adapter.name
            total = sum(path.stat().st_size for path in parts)
            row.update(file_bytes=total, effective_bpw=f"{8 * total / ORIGINAL_TEXT_PARAMS:.7f}")
            trial(name, *parts, image, "dev", "holdout", reference=reference)
            dev = score(result, "dev")
            holdout = score(result, "holdout")
            lost = len(dev["quality_gate"]["regressions"])
            held_out_lost = len(holdout["quality_gate"]["regressions"])
            row.update(coding_passed=dev["summary"]["coding"]["passed"], terminal_passed=dev["summary"]["terminal"]["passed"],
                       paired_regressions=lost, outcome="keep" if lost == held_out_lost == 0 else "discard",
                       detail=f"dev vs {reference_name}, {held_out_lost} regressions on holdout")
        except (FileNotFoundError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            row.update(outcome="crash", detail=f"{type(error).__name__}: {error}")
        journal_row(Path("results/results.tsv"), row)
        print(f"{name}: {row['outcome']}", flush=True)


if __name__ == "__main__":
    main()
