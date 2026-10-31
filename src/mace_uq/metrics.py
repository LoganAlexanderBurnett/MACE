"""Paired bootstrap over whole test trajectories.

Each replicate resamples test trajectories with replacement and is shared by every
method, so differences between methods are paired. Statistics are first reduced to one
row per trajectory, which keeps each trajectory's dependence across steps and outputs.
Indices come from NumPy's PCG64 generator with a fixed seed for each result.
"""
from __future__ import annotations

import numpy as np

REPLICATES = 10_000


def bootstrap_indices(n, *, seed, replicates=REPLICATES):
    """Resampled trajectory indices, shape (replicates, n)."""
    if n < 2 or replicates < 2:
        raise ValueError("Require two trajectories and two replicates")
    return np.random.default_rng(seed).integers(0, n, size=(replicates, n), dtype=np.int64)


def bootstrap_means(stat, indices, chunk=500):
    """Mean of per-trajectory statistics over each resample, shape (replicates, k)."""
    stat = np.asarray(stat, dtype=np.float64)
    flat = stat.reshape(len(stat), -1)
    n = len(stat)
    out = np.empty((len(indices), flat.shape[1]))
    for start in range(0, len(indices), chunk):
        rows = indices[start:start + chunk]
        counts = np.stack([np.bincount(r, minlength=n) for r in rows]).astype(np.float64)
        out[start:start + chunk] = counts @ flat / n
    return out.reshape(len(indices), *stat.shape[1:])


def interval(samples, confidence=0.95):
    """Percentile interval along axis 0."""
    tail = (1 - confidence) / 2
    return np.quantile(samples, [tail, 1 - tail], axis=0)


def spread_groups(spread, n_groups=10):
    """Group index of each point: points ranked by spread (stable sort), split into equal counts."""
    order = np.argsort(spread.ravel(), kind="stable")
    g = np.empty(spread.size, dtype=np.int8)
    g[order] = np.arange(spread.size) * n_groups // spread.size
    return g.reshape(spread.shape)
