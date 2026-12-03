"""Choose a sub-bit candidate on development scores and run the public coding subset."""

import argparse
import json
from pathlib import Path

from loop import completed, run_python, score


def evaluate(directory, baseline=None):
    if completed(directory, "plus"):
        return
    model = json.loads((directory / "model.json").read_text())
    recorded = model["command"]
    image = Path("sandbox-image.txt").read_text().strip()
    arguments = ["--name", directory.name, "--model", recorded[recorded.index("-m") + 1], "--image", image,
                 "--suite", "plus"]
    if "--ple" in recorded:
        arguments += ["--ple", recorded[recorded.index("--ple") + 1]]
    if "--lora-scaled" in recorded:
        arguments += ["--lora", recorded[recorded.index("--lora-scaled") + 1].rsplit(":", 1)[0]]
    if baseline:
        arguments += ["--baseline", baseline]
    run_python("trial.py", *arguments, log=directory / "public-coding-trial.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", help="Score a specific completed sub-bit development candidate")
    args = parser.parse_args()
    results = Path("results")
    pool = []
    for path in results.glob("*/model.json"):
        directory = path.parent
        model = json.loads(path.read_text())
        if not completed(directory, "dev") or model["effective_bits_per_original_text_parameter"] >= 1:
            continue
        dev = score(directory, "dev")
        if not dev["quality_gate"]:
            continue
        coding = dev["summary"]["coding"]["passed"]
        terminal = dev["summary"]["terminal"]["passed"]
        lost = len(dev["quality_gate"]["regressions"])
        pool.append((-min(coding, terminal), -coding - terminal, lost, model["model_file_bytes"], directory.name))
    if not pool:
        raise RuntimeError("The public subset requires a completed sub-bit development trial")
    names = {entry[-1] for entry in pool}
    if args.candidate and args.candidate not in names:
        raise ValueError("The chosen candidate has no completed sub-bit development result")
    tag = args.candidate or min(pool)[-1]
    candidate = results / tag
    baseline = results / score(candidate, "dev")["baseline"]
    print(f"HumanEval+ comparison: {tag}, reference {baseline.name}", flush=True)
    selection = "explicit candidate" if args.candidate else "development only"
    (results / f"public-coding-{tag}.json").write_text(json.dumps({"candidate": tag, "baseline": baseline.name,
                                                                 "selection": selection}, indent=2) + "\n")
    evaluate(baseline)
    evaluate(candidate, baseline)


if __name__ == "__main__":
    main()
