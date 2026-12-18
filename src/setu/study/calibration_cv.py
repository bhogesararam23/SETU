"""Forward-chaining cross-validation of the calibration, with baselines.

The pipeline's headline calibration number comes from one 60/40 split. One
split can be lucky, and a model that only beats raw output has not shown it
beats the corrections a city could apply for free. So each node's series is cut
into expanding-window folds (fit on everything before, score on the next
block - never the reverse, because next week's humidity must not inform
today's), and four corrections are scored on the same blocks:

    raw          the sensor's own PM2.5
    humidity     raw divided by the hygroscopic growth factor (no reference)
    linear       least squares on raw PM2.5, RH and temperature
    boosted      the pipeline's quantile gradient-boosted model

The unit of replication is the node, not the hour. Intervals are bootstrapped
over nodes, because hours inside a node are autocorrelated.

The US EPA's published performance targets for PM2.5 sensors (U.S. EPA, 2021,
EPA/600/R-20/280) are applied to every node-block: R^2 >= 0.70, slope 1.0 +/- 0.35,
intercept within +/-5 ug/m3, and RMSE <= 7 ug/m3 or NRMSE <= 30%. They were
written for field evaluation against a reference monitor. Here the reference is
the twin's ground truth, so a pass is a statement about the algorithm, not an
instrument certification.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..calibrate.model import CalibrationModel
from ..errors import CalibrationError
from ..twin import growth_factor
from .inference import contrast_family
from .stats import paired_diff_ci, summarise

METHODS = ("raw", "humidity", "linear", "boosted")
EPA_TARGETS = {"r2_min": 0.70, "slope": (0.65, 1.35), "intercept": (-5.0, 5.0),
               "rmse_max": 7.0, "nrmse_max": 0.30}


def forward_folds(n: int, folds: int = 5, min_train_frac: float = 0.4
                  ) -> list[tuple[slice, slice]]:
    """Expanding-window splits: train on [0, a), test on [a, b)."""
    if folds < 1 or not 0.1 <= min_train_frac < 1:
        raise ValueError("need folds >= 1 and 0.1 <= min_train_frac < 1")
    start = int(n * min_train_frac)
    edges = np.linspace(start, n, folds + 1).astype(int)
    return [(slice(0, int(edges[i])), slice(int(edges[i]), int(edges[i + 1])))
            for i in range(folds) if edges[i + 1] - edges[i] >= 24]


def _linear_fit(raw: pd.DataFrame, ref: pd.Series) -> np.ndarray:
    X = np.column_stack([np.ones(len(raw)), raw["pm25"], raw["rh"], raw["temp_c"]])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(ref.to_numpy())
    beta, *_ = np.linalg.lstsq(X[ok], ref.to_numpy()[ok], rcond=None)
    return beta


def _linear_predict(beta: np.ndarray, raw: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([np.ones(len(raw)), raw["pm25"], raw["rh"], raw["temp_c"]])
    return np.clip(X @ beta, 0.0, None)


def block_metrics(ref: np.ndarray, est: np.ndarray) -> dict[str, float]:
    """Error and EPA-target statistics of an estimate against its reference."""
    ok = np.isfinite(ref) & np.isfinite(est)
    ref, est = ref[ok], est[ok]
    if len(ref) < 24 or np.ptp(ref) < 1e-9:
        return {}
    err = est - ref
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res, ss_tot = float(np.sum(err ** 2)), float(np.sum((ref - ref.mean()) ** 2))
    # EPA regresses the sensor on the reference: sensor = slope * ref + intercept.
    slope, intercept = np.polyfit(ref, est, 1)
    r = float(np.corrcoef(ref, est)[0, 1])
    return {"mae": float(np.mean(np.abs(err))), "rmse": rmse,
            "bias": float(err.mean()), "r2": 1.0 - ss_res / ss_tot,
            "pearson_r2": r * r, "slope": float(slope), "intercept": float(intercept),
            "nrmse": rmse / max(float(ref.mean()), 1e-9), "n": int(len(ref))}


def _r(x):
    return None if x is None else float(f"{x:.6g}")


def meets_epa(m: dict[str, float]) -> dict[str, bool]:
    t = EPA_TARGETS
    out = {"r2": m["pearson_r2"] >= t["r2_min"],
           "slope": t["slope"][0] <= m["slope"] <= t["slope"][1],
           "intercept": t["intercept"][0] <= m["intercept"] <= t["intercept"][1],
           "error": m["rmse"] <= t["rmse_max"] or m["nrmse"] <= t["nrmse_max"]}
    out["all"] = all(out.values())
    return out


def evaluate_node(raw: pd.DataFrame, truth: pd.Series, *, b: float = 0.20,
                  folds: int = 5, threshold: float | None = None,
                  features: Sequence[str] | None = None
                  ) -> list[dict[str, object]]:
    """Every method on every fold of one node. Rows are (fold, method)."""
    rows: list[dict[str, object]] = []
    for k, (tr, te) in enumerate(forward_folds(len(raw), folds)):
        raw_tr, raw_te = raw.iloc[tr], raw.iloc[te]
        ref_tr, ref_te = truth.iloc[tr], truth.iloc[te].to_numpy()
        preds: dict[str, np.ndarray] = {
            "raw": raw_te["pm25"].to_numpy(),
            "humidity": (raw_te["pm25"] / growth_factor(raw_te["rh"], b)).to_numpy(),
            "linear": _linear_predict(_linear_fit(raw_tr, ref_tr), raw_te),
        }
        cover = None
        try:
            model = (CalibrationModel(target="pm25") if features is None else
                     CalibrationModel(target="pm25", features=features)).fit(raw_tr, ref_tr)
            cal = model.predict(raw_te)
            preds["boosted"] = cal["value"].to_numpy()
            inside = (ref_te >= cal["low"].to_numpy()) & (ref_te <= cal["high"].to_numpy())
            cover = float(inside.mean())
        except CalibrationError:
            pass
        for name, est in preds.items():
            m = block_metrics(ref_te, est)
            if not m:
                continue
            row = {"fold": k, "method": name, **m,
                   **{f"epa_{a}": v for a, v in meets_epa(m).items()}}
            if name == "boosted":
                row["coverage"] = cover
            if threshold is not None:
                hit = ref_te >= threshold
                row["threshold_accuracy"] = float(((est >= threshold) == hit).mean())
            rows.append(row)
    return rows


def run(twin_obj, nodes: Sequence, *, folds: int = 5, threshold: float = 15.0
        ) -> dict[str, object]:
    """Cross-validate every node and summarise by method, over nodes."""
    per_node: dict[str, pd.DataFrame] = {}
    for node in nodes:
        raw, truth = twin_obj.raw(node), twin_obj.truth(node)["pm25"]
        if raw.attrs.get("dead"):
            continue                      # a dead bench is quarantined, not calibrated
        rows = evaluate_node(raw, truth, folds=folds, threshold=threshold)
        if rows:
            per_node[node.id] = pd.DataFrame(rows)
    if not per_node:
        raise CalibrationError("no node had enough usable hours to cross-validate")

    # One value per node per method: the mean over that node's folds.
    cols = ["mae", "rmse", "bias", "r2", "pearson_r2", "slope", "intercept",
            "threshold_accuracy", "epa_all", "epa_r2", "epa_slope",
            "epa_intercept", "epa_error", "coverage"]
    node_means = {
        node: df.groupby("method")[[c for c in cols if c in df]].mean()
        for node, df in per_node.items()}
    summary: dict[str, dict[str, object]] = {}
    for method in METHODS:
        have = [m.loc[method] for m in node_means.values() if method in m.index]
        if not have:
            continue
        frame = pd.DataFrame(have)
        summary[method] = {c: summarise(frame[c].tolist()) for c in frame.columns
                           if frame[c].notna().any()}
        summary[method]["nodes"] = int(len(frame))

    def per_node_series(method: str, col: str) -> list[float]:
        return [float(m.loc[method, col]) if method in m.index else float("nan")
                for m in node_means.values()]

    contrasts = {}
    paired: dict[str, list[float]] = {}
    for other in ("raw", "humidity", "linear"):
        a, b = per_node_series("boosted", "mae"), per_node_series(other, "mae")
        mean, lo, hi = paired_diff_ci(a, b)
        contrasts[f"boosted_minus_{other}_mae"] = {
            "mean": round(mean, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3),
            "boosted_better": bool(hi < 0)}
        paired[f"boosted_minus_{other}_mae"] = [
            x - y for x, y in zip(a, b) if np.isfinite(x) and np.isfinite(y)]
    # The three contrasts are one family: corrected together, over nodes.
    for name, res in contrast_family(paired).items():
        contrasts[name].update(
            unit="node", clusters=res["n"], test=f"paired sign-flip ({res['method']})",
            p=_r(res["p"]), p_floor=_r(res["floor"]), p_holm=_r(res["p_holm"]),
            holm_family=res["family_size"], significant_after_holm=res["reject_holm"])
    folds_used = int(max(df["fold"].max() for df in per_node.values()) + 1)
    return {"folds": folds_used, "nodes": sorted(per_node),
            "threshold_ugm3": threshold, "epa_targets": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in EPA_TARGETS.items()},
            "methods": summary, "contrasts": contrasts,
            "note": "Reference is the digital twin's ground truth; EPA targets "
                    "are applied to algorithm output, not to an instrument."}
