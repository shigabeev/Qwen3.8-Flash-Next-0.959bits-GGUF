"""Resume the fixed-budget autoresearch campaign and evaluate its best proposal."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent.parent
RECOVERY = ROOT / "recovery"
BASE = ROOT / "candidates/sc117-e192-h2-counts-ea9f82b8-p3_15"
CANDIDATES = RECOVERY / "candidates"
RUNS = RECOVERY / "runs"
JOURNAL = RECOVERY / "results.tsv"
GROUPS = ("humanevalplus", "gsm8k", "gpqa_diamond")


def load(path):
    return json.loads(path.read_text())


def first_shard(directory):
    return next(directory.glob("*00001-of-00002.gguf"), None)


def proposals():
    hybrid = first_shard(CANDIDATES / "sc117-hybrid-ple")
    if hybrid:
        yield "sc117-hybrid-ple", hybrid, None, None
    donor = CANDIDATES / "reap16-eall-h4-f16/build.json"
    if donor.is_file():
        description = {f["role"]: Path(f["path"]) for f in load(donor)["with_adapter"]["files"]}
        yield "reap16-4head", description["model"], description["ple"], None
        yield "reap16-4head-recovery", description["model"], description["ple"], description["lora"]
    adapter = CANDIDATES / "sc117-kd-r64.gguf"
    base = first_shard(BASE)
    if adapter.is_file() and base:
        yield "sc117-kd-r64", base, None, adapter
        # Test the combination separately because the adapter was fit on the original compact input states.
        if hybrid:
            yield "sc117-hybrid-ple-kd", hybrid, None, adapter
    for kind in ("ptq", "qat", "float-kd"):
        directory = CANDIDATES / f"sc117-{kind}-q8-head"
        model = first_shard(directory)
        if (directory / "qat.json").exists() and model:
            yield f"sc117-{kind}-q8-head", model, None, None


def process_active(name):
    path = RECOVERY / f"{name}.pid"
    if not path.is_file():
        return False
    pid = path.read_text().strip()
    state = subprocess.run(["ps", "-p", pid, "-o", "stat="], capture_output=True, text=True).stdout.strip()
    return bool(state and not state.startswith("Z"))


def log(proposal, mode, outcome, values=None):
    names = ("proposal", "mode", "outcome", "effective_bpw", "humanevalplus", "gsm8k", "gpqa_diamond",
             "selection_quality")
    row = dict.fromkeys(names, "")
    row.update(proposal=proposal, mode=mode, outcome=outcome)
    if values:
        paired, artifact = values
        stats = paired["against_sc117"]["metrics"]
        row.update(effective_bpw=f"{artifact['effective_bpw']:.9f}", selection_quality=paired["selection_quality"])
        row.update({group: f"{stats[group]['candidate_passed']}/{stats[group]['n']}" for group in GROUPS})
    initial = not JOURNAL.is_file()
    if not initial:
        with JOURNAL.open(newline="") as stream:
            previous = csv.DictReader(stream, delimiter="\t")
            if any(all(entry[key] == str(row[key]) for key in names) for entry in previous):
                return
    with JOURNAL.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, names, delimiter="\t")
        if initial:
            writer.writeheader()
        writer.writerow(row)


def run(item, mode):
    tag, model, ple, adapter = item
    location = RUNS / tag / mode
    paired = location / "paired.json"
    if not paired.is_file():
        cmd = ["flock", str(ROOT / "trial.lock"), sys.executable, "-u", str(RECOVERY / "benchmark.py"),
               "--name", tag, "--model", str(model), "--mode", mode]
        if ple:
            cmd += ["--ple", str(ple)]
        if adapter:
            cmd += ["--adapter", str(adapter)]
        with (RECOVERY / f"trial-{tag}-{mode}.log").open("a") as output:
            print(f"Starting {tag} ({mode})", flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    return load(paired), load(location / "artifact.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--ignore-live", action="store_true", help="Score only artifacts that are already ready")
    args = parser.parse_args()
    completed, errors = {}, set()
    while True:
        for item in proposals():
            tag = item[0]
            external = {"sc117-hybrid-ple": "screen-hybrid", "sc117-float-kd-q8-head": "float-control"}.get(tag)
            if tag in completed or tag in errors or (external and process_active(external)):
                continue
            try:
                values = run(item, "screen")
                log(tag, "screen", "scored", values)
                completed[tag] = (item, values)
                print(f"{tag} selection quality {values[0]['selection_quality']:.4f}", flush=True)
            except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
                log(tag, "screen", "error")
                errors.add(tag)
                print(f"{tag}: {error}", flush=True)
        if any(item[0] not in completed and item[0] not in errors for item in proposals()):
            if not any(process_active(name) for name in ("screen-hybrid", "float-control")):
                continue
        if args.ignore_live or not any(process_active(name) for name in ("training", "reap16-build", "screen-hybrid", "ple-build", "float-control")):
            break
        time.sleep(8)
    if not completed:
        raise RuntimeError("No under-budget proposal completed the frozen screen")
    ranked = sorted(completed.values(), key=lambda entry: (-entry[1][0]["selection_quality"], entry[1][1]["bytes"]))
    final = ranked[0][0]
    shortlist = [{"proposal": item[0], "score": values[0]["selection_quality"], "bytes": values[1]["bytes"]}
                 for item, values in ranked]
    (RECOVERY / "shortlist.json").write_text(json.dumps(shortlist, indent=2) + "\n")
    print(f"Best frozen screen: {final[0]} ({shortlist[0]['score']:.4f})", flush=True)
    if not args.screen_only:
        values = run(final, "full")
        log(final[0], "full", "selected", values)
        print(f"Completed full matched public benchmarks for {final[0]}", flush=True)


if __name__ == "__main__":
    main()
