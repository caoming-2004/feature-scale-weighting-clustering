"""Run the paper protocol, optionally checking or exporting the results."""

import argparse
import csv
import math
import os
from importlib.metadata import version
from pathlib import Path
from statistics import mean

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "3")

from clustering import config
from clustering.experiment import run_dataset, summarize


def verify(summary, datasets, reference=config.REFERENCE):
    """Match on experimental condition, independent of row order."""
    def key(row):
        return row["dataset"], row["algorithm"], row["method"]

    with reference.open(encoding="utf-8", newline="") as f:
        expected = [r for r in csv.DictReader(f) if r["dataset"] in datasets]

    truth = {key(r): r for r in expected}
    observed = {key(r) for r in summary}
    required = {
        (d, a, m) for d in datasets
        for a in ("K-Means", "DBSCAN") for m in config.METHODS
    }
    if (set(truth) != required or observed != required
            or len(truth) != len(expected) or len(observed) != len(summary)):
        raise ValueError("Missing, extra or duplicate experiment conditions.")

    for row in summary:
        for field in ("ari", "nmi", "delta_ari", "delta_nmi", "repeats",
                      "min_clusters", "noise"):
            target = float(truth[key(row)][field])
            if not math.isclose(row[field], target, rel_tol=0, abs_tol=1e-9):
                raise ValueError(
                    f"{key(row)} {field}: got {row[field]}, expected {target}"
                )


def display(rows):
    """Print one line per method and algorithm, averaged over selected datasets."""
    print(f"{'Algorithm':<10} {'Method':<7} {'ARI':>8} {'NMI':>8} "
          f"{'dARI':>8} {'dNMI':>8}")
    for algorithm in ("K-Means", "DBSCAN"):
        for method in config.METHODS:
            subset = [r for r in rows if r["algorithm"] == algorithm
                      and r["method"] == method]
            metrics = ("ari", "nmi", "delta_ari", "delta_nmi")
            scores = [mean(r[field] for r in subset) for field in metrics]
            print(f"{algorithm:<10} {method:<7} " +
                  " ".join(f"{v:8.4f}" for v in scores))


def export(directory, runs, summary):
    directory.mkdir(parents=True, exist_ok=False)
    for filename, data in (("runs.csv", runs), ("summary.csv", summary)):
        with (directory / filename).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=config.DATASETS, help="default: all six")
    parser.add_argument("--check", action="store_true", help="compare with results/paper.csv")
    parser.add_argument("--out", type=Path, help="export to a new directory")
    args = parser.parse_args()
    if int(version("threadpoolctl").split(".")[0]) < 3:
        parser.error("Activate the project environment with threadpoolctl 3.5.0 "
                     "or install requirements.txt in a new virtual environment.")
    if args.out and args.out.exists():
        parser.error("--out requires a new directory; choose an unused path.")
    datasets = [args.dataset] if args.dataset else list(config.DATASETS)
    runs = []
    for name in datasets:
        print(f"Running {name} ...", flush=True)
        runs.extend(run_dataset(name))

    summary = summarize(runs)
    display(summary)
    if args.check:
        verify(summary, datasets)
        print(f"PASS: {len(runs)} runs, {len(summary)} conditions.")
    if args.out:
        export(args.out, runs, summary)


if __name__ == "__main__":
    main()
