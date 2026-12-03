"""Compare task outcomes from complete, matched public benchmark runs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random


def metric_rows(report):
    metrics = {}
    for row in report["tasks"]:
        for benchmark, passed in row["metrics"].items():
            metrics.setdefault(benchmark, {})[row["id"]] = passed
    return metrics


def paired_statistics(reference, candidate, reps=20000):
    if reference.keys() != candidate.keys() or not reference:
        raise ValueError("The report pair uses a different task set")
    deltas = {name: int(candidate[name]) - int(before) for name, before in reference.items()}
    counts = Counter(deltas.values())
    n = len(reference)
    lost = counts[-1]
    gained = counts[1]
    discordant = lost + gained
    exact_p = (min(1, 2 * sum(comb(discordant, j) for j in range(min(lost, gained) + 1)) / 2 ** discordant)
               if discordant else 1.0)
    population = [-1, 0, 1]
    weights = [counts[value] for value in population]
    rng = random.Random(217)
    bootstrap = sorted(sum(rng.choices(population, weights=weights, k=n)) for _ in range(reps))
    low, high = (bootstrap[int((reps - 1) * percentile)] * 100 / n for percentile in (0.025, 0.975))
    return {
        "n": n, "reference_passed": sum(reference.values()), "candidate_passed": sum(candidate.values()),
        "lost": lost, "gained": gained, "delta_pct_points": (gained - lost) * 100 / n,
        "bootstrap_95_pct_points": [low, high], "exact_mcnemar_p": exact_p,
        "lost_tasks": [name for name, change in deltas.items() if change == -1],
        "gained_tasks": [name for name, change in deltas.items() if change == 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    documents = [json.loads(path.read_text()) for path in (args.reference, args.candidate)]
    if not all(document["complete"] for document in documents):
        raise ValueError("A paired comparison requires all frozen tasks on both sides")
    if documents[0]["task_manifest_sha256"] != documents[1]["task_manifest_sha256"]:
        raise ValueError("Reference and candidate were graded against different task files")
    left, right = map(metric_rows, documents)
    if left.keys() != right.keys():
        raise ValueError("The paired reports contain different metrics")
    result = {
        "task_manifest_sha256": documents[0]["task_manifest_sha256"],
        "reference_grade_sha256": sha256(args.reference.read_bytes()).hexdigest(),
        "candidate_grade_sha256": sha256(args.candidate.read_bytes()).hexdigest(),
        "metrics": {name: paired_statistics(left[name], right[name]) for name in left},
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for name, metric in result["metrics"].items():
        print(f"{name}: {metric['reference_passed']}/{metric['n']} → {metric['candidate_passed']}/{metric['n']}"
              f", {metric['delta_pct_points']:+.1f} pp, {metric['lost']} lost, {metric['gained']} gained,"
              f" 95% CI {metric['bootstrap_95_pct_points']}, p={metric['exact_mcnemar_p']:.3g}")


if __name__ == "__main__":
    main()
