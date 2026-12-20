"""Compute paired results from the input arrays alone."""

from statistics import mean

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from . import config
from .algorithms import dbscan, initial_centers, kmeans
from .features import transform


def load_dataset(name):
    n, d, _ = config.DATASETS[name]
    with np.load(config.DATA / f"{name}.npz", allow_pickle=False) as data:
        x = np.ascontiguousarray(data["X"], dtype=np.float64)
        y = data["y"]
    if x.shape != (n, d) or y.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"Invalid input arrays for {name}.")
    return x, y


def score(name, algorithm, method, y, labels, seed=None, eps=None):
    """Noise is one group for external scores, excluded from the cluster count."""
    return {
        "dataset": name, "algorithm": algorithm, "method": method,
        "seed": seed, "eps": eps,
        "ari": adjusted_rand_score(y, labels),
        "nmi": normalized_mutual_info_score(y, labels, average_method="arithmetic"),
        "clusters": len(np.unique(labels[labels >= 0])),
        "noise": int(np.count_nonzero(labels == -1)),
    }


def run_dataset(name):
    x, y = load_dataset(name)
    k = config.DATASETS[name][2]
    starts = initial_centers(x, k)
    rows = []
    with threadpool_limits(limits=3 if name == "MNIST" else 1):
        for method in config.METHODS:
            z = transform(x, method)
            for seed, candidates in starts.items():
                labels = kmeans(z, candidates)
                rows.append(score(name, "K-Means", method, y, labels, seed=seed))
            labels, eps = dbscan(z)
            rows.append(score(name, "DBSCAN", method, y, labels, eps=eps))
    return rows


def summarize(runs):
    """Take means over seeds, then subtract each dataset/algorithm's own Raw."""
    groups = {}
    for run in runs:
        key = run["dataset"], run["algorithm"], run["method"]
        groups.setdefault(key, []).append(run)

    scores = {
        key: tuple(mean(r[m] for r in rows) for m in ("ari", "nmi"))
        for key, rows in groups.items()
    }
    summary = []
    for (name, algorithm, method), group in groups.items():
        ari, nmi = scores[name, algorithm, method]
        base_ari, base_nmi = scores[name, algorithm, "Raw"]
        summary.append({
            "dataset": name, "algorithm": algorithm, "method": method,
            "ari": ari, "nmi": nmi, "delta_ari": ari - base_ari,
            "delta_nmi": nmi - base_nmi, "repeats": len(group),
            "min_clusters": min(r["clusters"] for r in group),
            "noise": mean(r["noise"] for r in group),
        })
    return summary
