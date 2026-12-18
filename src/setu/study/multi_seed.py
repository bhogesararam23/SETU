"""Ten-seed headlines and a held-out untuned twin (X012).

Extends X004's five-seed robustness check: bootstrap intervals over at least
ten twin seeds on the tuned default, plus the same metrics and generator label
shares on the pre-apportionment (untuned) injection rates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..config import load_signatures
from . import robustness
from .stats import summarise

SEEDS = (20261010, 7, 19, 101, 2027, 42, 99, 256, 512, 1024)

#: Pre-apportionment TwinConfig fields from repository history (bcaf145).
UNTUNED: dict[str, object] = {
    "burning_night_probability": 0.18,
    "construction_node_fraction": 0.25,
    "burning_node_fraction": 0.20,
    "construction_campaign_days": 12,
    "road_factor_low": 0.85,
    "road_factor_spread": 0.75,
    "traffic_fine_fraction": 0.10,
    "secondary_rh_slope": 0.12,
}


def _label_shares(result) -> dict[str, float]:
    """Generator dominant-source shares over classifiable (named) hours."""
    sigs, _ = load_signatures()
    labels = pd.concat([p.truth["dominant_source"] for p in result.products.values()])
    classifiable = labels[labels.isin(list(sigs))]
    if classifiable.empty:
        return {k: 0.0 for k in sigs}
    shares = classifiable.value_counts(normalize=True)
    return {k: round(float(shares.get(k, 0.0)), 4) for k in sigs}


def _share_vs_bands(mean_shares: Mapping[str, float]) -> dict[str, object]:
    sigs, _ = load_signatures()
    rows = {}
    outside = []
    for key, sig in sigs.items():
        lo, hi = sig.published_share
        observed = float(mean_shares.get(key, 0.0))
        within = bool(lo <= observed <= hi)
        rows[key] = {"share": round(observed, 4), "published_low": lo,
                     "published_high": hi, "within": within}
        if not within:
            outside.append(key)
    return {"by_source": rows, "outside": outside,
            "any_outside": bool(outside)}


def _summarise_seeds(per_seed: Mapping[int, Mapping[str, float]]) -> dict[str, object]:
    metrics = sorted({k for h in per_seed.values() for k in h})
    summary = {}
    for m in metrics:
        vals = [h[m] for h in per_seed.values() if m in h]
        s = summarise(vals)
        finite = [v for v in vals if np.isfinite(v)]
        s["min"] = round(float(min(finite)), 3) if finite else None
        s["max"] = round(float(max(finite)), 3) if finite else None
        summary[m] = s
    return summary


def run(seeds: Sequence[int] = SEEDS, *, nodes: int = 12, days: int = 92,
        threshold: float = 15.0,
        pipeline_run: Callable | None = None,
        log: Callable[[str], None] = print) -> dict[str, object]:
    if len(seeds) < 10:
        raise ValueError("multi_seed needs at least ten seeds")
    if pipeline_run is None:
        from ..pipeline import run as pipeline_run

    tuned_heads: dict[int, dict[str, float]] = {}
    untuned_heads: dict[int, dict[str, float]] = {}
    untuned_shares: dict[int, dict[str, float]] = {}
    for seed in seeds:
        log(f"[multi_seed] tuned seed {seed}")
        tuned = pipeline_run("rajkot", past_days=days, node_limit=nodes,
                             verbose=False, threshold=threshold,
                             twin_seed=int(seed))
        tuned_heads[int(seed)] = robustness.headline(tuned)
        log(f"[multi_seed] untuned seed {seed}")
        untuned = pipeline_run("rajkot", past_days=days, node_limit=nodes,
                               verbose=False, threshold=threshold,
                               twin_seed=int(seed), twin_overrides=UNTUNED)
        untuned_heads[int(seed)] = robustness.headline(untuned)
        untuned_shares[int(seed)] = _label_shares(untuned)

    tuned_metrics = _summarise_seeds(tuned_heads)
    untuned_metrics = _summarise_seeds(untuned_heads)
    mean_untuned_shares = {
        k: float(np.mean([untuned_shares[s][k] for s in untuned_shares]))
        for k in next(iter(untuned_shares.values()))
    }
    bands = _share_vs_bands(mean_untuned_shares)

    attr_t = tuned_metrics["attribution_accuracy"]
    attr_u = untuned_metrics["attribution_accuracy"]
    attr_drop = abs(float(attr_t["mean"]) - float(attr_u["mean"]))
    cal_ok = all(
        tuned_heads[s]["calibration_mae_after"] < tuned_heads[s]["calibration_mae_before"]
        for s in tuned_heads)

    return {
        "seeds": [int(s) for s in seeds],
        "nodes": nodes, "days": days, "threshold_ugm3": threshold,
        "untuned_overrides": dict(UNTUNED),
        "tuned": {"per_seed": tuned_heads, "metrics": tuned_metrics},
        "untuned": {"per_seed": untuned_heads, "metrics": untuned_metrics,
                    "label_shares_per_seed": untuned_shares,
                    "label_shares_mean": {k: round(v, 4) for k, v in mean_untuned_shares.items()},
                    "label_shares_vs_bands": bands},
        "H1_attribution_above_chance": {
            "mean": attr_t["mean"], "ci_low": attr_t["ci_low"],
            "ci_high": attr_t["ci_high"], "chance": 0.20,
            "within_bound": bool(attr_t["ci_low"] > 0.20)},
        "H2_calibration_helps_every_seed": {
            "within_bound": bool(cal_ok),
            "n_seeds": len(tuned_heads)},
        "H3_untuned_shares_outside_band": {
            "outside": bands["outside"],
            "within_bound": bool(bands["any_outside"]),
            "by_source": bands["by_source"]},
        "H4_attribution_close_tuned_vs_untuned": {
            "tuned_mean": attr_t["mean"], "untuned_mean": attr_u["mean"],
            "abs_diff": round(attr_drop, 4), "bound": 0.05,
            "within_bound": bool(attr_drop <= 0.05)},
        "note": "Untuned rates are the pre-apportionment defaults; weather is the same snapshot.",
    }
