"""Each treatment acts on the original features, never on another treatment."""

import numpy as np
from scipy.stats import rankdata


def weights(x, method):
    """Return diagonal metric weights. Ignore constant columns when normalizing."""
    active = np.ptp(x, axis=0) > 0
    if not active.any():
        raise ValueError("All features are constant.")

    a = np.ascontiguousarray(x[:, active])
    if method == "PCA":
        centered = a - a.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        w = vectors[:, -1] ** 2
    elif method == "Corr":
        # Include the diagonal term. A single active column has weight one.
        corr = np.atleast_2d(np.corrcoef(a, rowvar=False))
        w = 1.0 / np.abs(corr).sum(axis=1)
    else:
        raise ValueError(f"Unknown weighting method: {method}")

    full = np.ones(x.shape[1])
    full[active] = w / w.mean()
    return full


def transform(x, method):
    """Scale coordinates by sqrt(w) to realize a weighted squared distance."""
    if method == "Raw":
        return x
    if method == "Log1p":
        if np.any(x < 0):
            raise ValueError("The paper's Log1p protocol requires nonnegative data.")
        return np.log1p(x)
    if method == "Rank":
        ranks = [rankdata(col, method="average") for col in x.T]
        return np.column_stack(ranks) / len(x)
    return x * np.sqrt(weights(x, method))
