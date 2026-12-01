"""Group-level bootstrap. The resample unit is the context group, never a token row."""

from __future__ import annotations

import numpy as np

from preregistered import BOOTSTRAP, BOOTSTRAP_SEED


def group_mean_interval(values, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    x = np.asarray(list(values), dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Need a finite vector of independent context groups.")
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[draw].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {"n": int(len(x)), "mean": float(x.mean()), "ci95": [float(low), float(high)]}


def paired_difference(left, right, n_boot=BOOTSTRAP, seed=BOOTSTRAP_SEED):
    a = np.asarray(list(left), dtype=np.float64)
    b = np.asarray(list(right), dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("Paired group vectors must match.")
    return group_mean_interval(a - b, n_boot=n_boot, seed=seed)
