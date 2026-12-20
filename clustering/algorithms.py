"""Matched K-Means starts and per-input DBSCAN radii."""

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN, KMeans

from . import config


def initial_centers(x, k):
    """Draw row indices once on raw X, then reuse them for every treatment."""
    starts = {}
    for seed in config.SEEDS:
        rng = np.random.default_rng(seed)
        starts[seed] = []
        for _ in range(config.STARTS):
            for _ in range(100):
                ids = rng.choice(len(x), k, replace=False)
                if len(np.unique(x[ids], axis=0)) == k:
                    starts[seed].append(ids)
                    break
            else:
                raise ValueError("Failed to draw distinct initial centers.")
    return starts


def kmeans(x, starts):
    """Keep the lowest-inertia solution from the matched starts for one seed."""
    # One translation and one scale for the whole matrix preserve the metric.
    shifted = x - x[0]
    scale = np.abs(shifted).max()
    if not scale > 0:
        raise ValueError("K-Means requires distinct observations.")
    z = np.ascontiguousarray(np.round(shifted / scale, 12))
    best = None
    for ids in starts:
        model = KMeans(
            n_clusters=len(ids), init=z[ids], n_init=1, algorithm="lloyd",
            random_state=0, tol=config.TOL, max_iter=config.MAX_ITER,
        ).fit(z)
        if best is None or model.inertia_ < best.inertia_:
            best = model
    return best.labels_


def dbscan(x):
    """Use the median fifth-neighbor distance, counting the point itself."""
    distances = pdist(x)
    scale = distances.max()
    if not scale > 0:
        raise ValueError("DBSCAN requires distinct observations.")
    # Match the paper's tie handling and report eps in the input's own units.
    matrix = squareform(np.round(distances / scale, 12))
    col = config.MIN_PTS - 1
    neighbors = np.partition(matrix, col, axis=1)[:, col]
    eps = float(np.quantile(neighbors, config.QUANTILE))
    if eps <= 0:
        raise ValueError("The selected neighbor radius is zero.")
    labels = DBSCAN(
        eps=eps, min_samples=config.MIN_PTS, metric="precomputed", n_jobs=1
    ).fit_predict(matrix)
    return labels, eps * scale
