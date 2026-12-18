"""Small, dependency-free summary statistics shared by the studies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def bootstrap_ci(values: Sequence[float], level: float = 0.95,
                 draws: int = 4000, seed: int = 20261010
                 ) -> tuple[float, float, float]:
    """Mean and a percentile bootstrap interval over the supplied units.

    The unit is whatever the caller says is independent (a node, a seed), not
    an hour: hours within a node are autocorrelated, so an interval over hours
    would be far narrower than the evidence supports.
    """
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(x) == 1:
        return float(x[0]), float(x[0]), float(x[0])
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(draws, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(x.mean()), float(lo), float(hi)


def paired_diff_ci(a: Sequence[float], b: Sequence[float], **kw
                   ) -> tuple[float, float, float]:
    """Mean of (a - b) per unit with a bootstrap interval: does A beat B?"""
    d = [x - y for x, y in zip(a, b)
         if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    return bootstrap_ci(d, **kw)


def summarise(values: Sequence[float], digits: int = 3) -> dict[str, float | int]:
    mean, lo, hi = bootstrap_ci(values)
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    return {"n": int(len(x)), "mean": round(mean, digits),
            "ci_low": round(lo, digits), "ci_high": round(hi, digits),
            "sd": round(float(x.std(ddof=1)), digits) if len(x) > 1 else 0.0}
