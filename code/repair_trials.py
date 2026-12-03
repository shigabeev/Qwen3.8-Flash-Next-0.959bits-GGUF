"""Fit n-gram recovery on separate calibration tokens and score full models."""

import json
from pathlib import Path
import subprocess

from loop import ORIGINAL_TEXT_PARAMS, get_source, journal_row, run_python, score, second_shard


def main():
    source = get_source("ninnix")
    peer = second_shard(source)
    reference = Path("results/coder-reference")
    image = Path("sandbox-image.txt").read_text().strip()
    token_ids = json.loads(Path("calibration/token-ids.json").read_text())
    if len(token_ids) < 5000:
        raise ValueError("Lookup recovery needs at least 5,000 calibration tokens")
    cutoff = len(token_ids) * 3 // 4
    train, valid = Path("calibration/ple-train.json"), Path("calibration/ple-valid.json")
    train.write_text(json.dumps(token_ids[:cutoff]))
    valid.write_text(json.dumps(token_ids[cutoff:]))
    results = Path("results")

    for experts, heads, lora in ((256, 0, False), (200, 2, True)):
        label = f"ninnix-e{experts}-h{heads}-" + ("ridge" if lora else "mean")
        print(f"Testing {label}", flush=True)
        row = {"proposal": label, "family": "ninnix", "experts": experts, "ple_heads": heads,
               "ranker": "router-norm"}
        candidate = Path("candidates") / label
        recovery = Path("ple-cache/ninnix") / label
        log = results / f"{label}-build.log"
        try:
            if not (recovery / "repair.json").is_file():
                repair = ["--model", source, "--input", peer, "--tokens", train, "--heldout-tokens", valid,
                          "--output-dir", recovery]
                if lora:
                    repair += ["--head-ids", "0,8", "--ridge", "0.1"]
                run_python("ple_repair.py", *repair, log=log, timeout=600)
            if not (candidate / source.name).is_file():
                run_python("prune.py", "--input", source, "--keep", experts, "--metadata-overrides", recovery / "ple.json",
                           "--peer-override", recovery / "repaired.ple.gguf", "--output", candidate, log=log)
            model = candidate / source.name
            adapter = recovery / "ple-lora.gguf"
            size = model.stat().st_size + second_shard(model).stat().st_size
            if lora:
                size += adapter.stat().st_size
            row.update(file_bytes=size, effective_bpw=f"{8 * size / ORIGINAL_TEXT_PARAMS:.7f}")
            args = ["--model", model, "--name", label, "--image", image, "--suite", "dev", "holdout",
                    "--baseline", reference]
            if lora:
                args += ["--lora", adapter]
            run_python("trial.py", *args, log=results / f"{label}-trial.log", timeout=2400)
            dev = score(results / label, "dev")
            holdout = score(results / label, "holdout")
            lost = len(dev["quality_gate"]["regressions"])
            holdout_lost = len(holdout["quality_gate"]["regressions"])
            row.update(coding_passed=dev["summary"]["coding"]["passed"], terminal_passed=dev["summary"]["terminal"]["passed"],
                       paired_regressions=lost, outcome="keep" if lost == holdout_lost == 0 else "discard",
                       detail=f"dev vs coder-reference, {holdout_lost} regressions on holdout")
        except (FileNotFoundError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            row.update(outcome="crash", detail=f"{type(error).__name__}: {error}")
        journal_row(results / "results.tsv", row)
        print(f"{label}: {row['outcome']}", flush=True)


if __name__ == "__main__":
    main()
