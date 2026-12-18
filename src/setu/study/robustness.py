"""Do the headline numbers survive a different draw of the digital twin?

Every number in `results/` comes from one seed: one set of node gains, one set
of dead and obstructed benches, one set of synthetic events. A result that only
holds for that draw is a property of the draw. This reruns the whole pipeline
under several seeds and reports each headline metric as a mean with a bootstrap
interval over seeds, plus its observed range.

The real weather is the same in every replicate (it is the committed Open-Meteo
snapshot), so what varies is exactly what the twin invents: sensor errors,
failures, point sources and their timing. Intervals therefore describe
sensitivity to the simulation's randomness, and say nothing about how a real
fleet would differ from the simulation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .stats import summarise


def _mean_of(rows: Sequence[dict], dotted: str) -> float:
    vals = []
    for row in rows:
        cur = row
        for key in dotted.split("."):
            cur = cur.get(key) if isinstance(cur, dict) else None
            if cur is None:
                break
        if isinstance(cur, (int, float)):
            vals.append(float(cur))
    return float(np.mean(vals)) if vals else float("nan")


def headline(result) -> dict[str, float]:
    """The numbers the README quotes, from one pipeline result."""
    a, r = result.attribution, result.response
    out = {
        "calibration_mae_before": _mean_of(result.calibration, "before.mae"),
        "calibration_mae_after": _mean_of(result.calibration, "after.mae"),
        "calibration_r2_after": _mean_of(result.calibration, "after.r2"),
        "interval_coverage": _mean_of(result.calibration, "interval_coverage"),
        "transfer_mae_after": float(result.transfer.get("mean_mae_after", float("nan"))),
        "attribution_accuracy": float(a["accuracy"]),
        "attribution_accuracy_above_060": float(a["accuracy_above_060"]),
        "attribution_abstained": float(a["abstained"]),
        "dispatches": float(r["actions"]),
        "suppressed": float(r["suppressed"]),
        "nodes_quarantined": float(len(result.summary.get("quarantined", []))),
    }
    for row in result.forecast:
        out[f"forecast_skill_{row['horizon_h']}h"] = float(row["skill_vs_persistence"])
    return out


def run(seeds: Sequence[int], *, nodes: int = 12, days: int = 92,
        threshold: float = 15.0,
        pipeline_run: Callable | None = None) -> dict[str, object]:
    if len(seeds) < 2:
        raise ValueError("robustness needs at least two seeds")
    if pipeline_run is None:
        from ..pipeline import run as pipeline_run
    per_seed = {}
    for seed in seeds:
        res = pipeline_run("rajkot", past_days=days, node_limit=nodes,
                           verbose=False, threshold=threshold, twin_seed=int(seed))
        per_seed[int(seed)] = headline(res)
    metrics = sorted({k for h in per_seed.values() for k in h})
    summary = {}
    for m in metrics:
        vals = [h[m] for h in per_seed.values() if m in h]
        s = summarise(vals)
        finite = [v for v in vals if np.isfinite(v)]
        s["min"] = round(float(min(finite)), 3) if finite else None
        s["max"] = round(float(max(finite)), 3) if finite else None
        summary[m] = s
    skills = [m for m in metrics if m.startswith("forecast_skill_")]
    return {"seeds": [int(s) for s in seeds], "nodes": nodes, "days": days,
            "threshold_ugm3": threshold, "per_seed": per_seed,
            "metrics": summary,
            "forecast_skill_positive_in_every_seed": {
                m: bool(all(h[m] > 0 for h in per_seed.values() if m in h))
                for m in skills},
            "note": "Replicates differ only in the twin's randomness; the "
                    "background weather is the same committed snapshot."}
