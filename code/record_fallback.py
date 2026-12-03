"""Record completed Bubblewrap proposals in the autoresearch experiment journal."""

import csv
import json
from pathlib import Path
import re

from loop import journal_row


def main():
    results = Path("results")
    journal = results / "results.tsv"
    with journal.open(newline="") as stream:
        recorded = {row["proposal"] for row in csv.DictReader(stream, delimiter="\t")}
    audit = json.loads((results / "artifact-audit.json").read_text())["trials"]
    for name, checkpoint in sorted(audit.items()):
        match = re.fullmatch(r"(sc117|ninnix)-e(\d+)-h(\d+)-(.+)-bwrap", name)
        if not match or name in recorded:
            continue
        family, experts, heads, kind = match.groups()
        directory = results / "regraded" / name
        if not (directory / "dev.json").is_file():
            continue
        dev = json.loads((directory / "dev.json").read_text())
        dev_losses = len(dev["quality_gate"]["regressions"])
        holdout_path = directory / "holdout.json"
        holdout_losses = None
        if holdout_path.is_file():
            holdout = json.loads(holdout_path.read_text())
            holdout_losses = len(holdout["quality_gate"]["regressions"])
        chosen = "keep" if dev_losses == holdout_losses == 0 else "discard"
        detail = f"final paired regrade against {dev['baseline']}"
        if holdout_losses is not None:
            detail += f", {holdout_losses} holdout regressions"
        row = {
            "proposal": name, "family": family, "experts": experts, "ple_heads": heads,
            "ranker": "counts" if kind.startswith("counts") else "router-norm",
            "file_bytes": checkpoint["checkpoint_bytes"],
            "effective_bpw": f"{checkpoint['effective_whole_text_bpw']:.7f}",
            "coding_passed": dev["summary"]["coding"]["passed"],
            "terminal_passed": dev["summary"]["terminal"]["passed"], "paired_regressions": dev_losses,
            "outcome": chosen, "detail": detail,
        }
        journal_row(journal, row)


if __name__ == "__main__":
    main()
