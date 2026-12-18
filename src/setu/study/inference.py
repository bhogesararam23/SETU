"""Inference that respects what is actually independent.

Three rules this module exists to enforce:

1. **The unit is declared.** Every test takes per-cluster values (one number per
   node, per seed, per work) and the result carries `n` clusters. Hours inside a
   node are autocorrelated; a test over hours would be far too confident.
2. **The floor is reported.** A permutation test over k clusters cannot return a
   p-value below 1/2^(k-1) (two-sided, exact) or about 1/draws (Monte Carlo).
   Quoting "p < 1e-6" from 14 nodes would be arithmetic fiction, so the floor
   travels with the p-value.
3. **A family is corrected as a family.** Contrasts reported together are
   corrected together (Holm), and the family is named before the numbers are
   looked at.

Nothing here estimates between-seed or between-installation variance unless the
clusters it is given *are* seeds or installations. It says which it was given.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

import numpy as np

#: Enumerate all 2^k sign assignments up to this many clusters; sample beyond.
EXACT_MAX_CLUSTERS = 16


def sign_flip_test(diffs: Sequence[float], *, draws: int = 20000, seed: int = 7
                   ) -> dict[str, object]:
    """Two-sided paired sign-flip (randomisation) test of a zero mean difference.

    `diffs` holds one paired difference per cluster. Under the null the sign of
    each is exchangeable. The statistic is the absolute mean. The p-value is
    (1 + #{|T*| >= |T|}) / (1 + N) for Monte Carlo and the exact proportion when
    all 2^k assignments are enumerated, so it is never reported as zero.
    """
    d = np.asarray([x for x in diffs if x is not None and np.isfinite(x)], float)
    k = len(d)
    if k < 2:
        return {"p": None, "n": int(k), "method": "none",
                "floor": None, "observed": float(d.mean()) if k else None}
    observed = abs(d.mean())
    tol = 1e-12 * max(1.0, float(np.abs(d).max()))
    if k <= EXACT_MAX_CLUSTERS:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
        stats = np.abs((signs * d).mean(axis=1))
        p = float((stats >= observed - tol).mean())
        return {"p": p, "n": k, "method": "exact", "floor": 1.0 / 2 ** (k - 1),
                "observed": float(d.mean())}
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(draws, k))
    stats = np.abs((signs * d).mean(axis=1))
    hits = int((stats >= observed - tol).sum())
    return {"p": (1 + hits) / (1 + draws), "n": k, "method": "monte_carlo",
            "draws": draws, "seed": seed, "floor": 1.0 / (1 + draws),
            "observed": float(d.mean())}


def holm(pvalues: Mapping[str, float | None], alpha: float = 0.05
         ) -> dict[str, dict[str, object]]:
    """Holm-Bonferroni over a declared family.

    A test with no p-value (too few clusters) is excluded from the family and
    reported as untested; it is not counted as a non-rejection.
    """
    live = {k: v for k, v in pvalues.items() if v is not None}
    m = len(live)
    out: dict[str, dict[str, object]] = {
        k: {"p": None, "p_holm": None, "reject": None, "tested": False}
        for k in pvalues}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(live.items(), key=lambda kv: kv[1])):
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)            # adjusted p-values are monotone
        out[name] = {"p": float(p), "p_holm": float(running),
                     "reject": bool(running < alpha), "tested": True}
    return out


def design_effect(values: Sequence[float], clusters: Sequence) -> dict[str, float]:
    """Kish design effect from the one-way ANOVA intraclass correlation.

    deff = 1 + (m - 1) * icc, with m the mean cluster size; the effective sample
    size is n / deff. Reported so a large item count is never mistaken for a
    large independent sample; it does not replace the count of clusters.
    """
    x = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(x)
    x, c = x[ok], c[ok]
    labels = np.unique(c)
    k, n = len(labels), len(x)
    if k < 2 or n <= k:
        return {"n": int(n), "clusters": int(k), "icc": float("nan"),
                "design_effect": float("nan"), "n_effective": float("nan")}
    groups = [x[c == g] for g in labels]
    grand = x.mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    m0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    icc = max(0.0, (msb - msw) / (msb + (m0 - 1) * msw)) if (msb + (m0 - 1) * msw) > 0 else 0.0
    mbar = n / k
    deff = 1.0 + (mbar - 1.0) * icc
    return {"n": int(n), "clusters": int(k), "icc": float(icc),
            "design_effect": float(deff), "n_effective": float(n / deff)}


def contrast_family(per_unit: Mapping[str, Sequence[float]], *, alpha: float = 0.05,
                    draws: int = 20000, seed: int = 7) -> dict[str, dict[str, object]]:
    """Sign-flip every named paired-difference vector, then Holm across them."""
    tests = {name: sign_flip_test(v, draws=draws, seed=seed)
             for name, v in per_unit.items()}
    corrected = holm({k: t["p"] for k, t in tests.items()}, alpha)
    return {name: {**tests[name], "p_holm": corrected[name]["p_holm"],
                   "reject_holm": corrected[name]["reject"],
                   "family_size": sum(1 for t in tests.values() if t["p"] is not None)}
            for name in per_unit}
