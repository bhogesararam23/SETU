"""CUSUM settings vs known twin gain-drift (X011).

Absolute post-fit residuals quarantine every live node on the committed window.
This study grids CUSUM parameters on absolute and peer-relative residuals,
scores sensitivity / specificity / time-to-detection against twin
drift_fraction labels over several seeds, and selects a setting by the
registered rule.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .. import grid, twin
from ..calibrate import CalibrationModel, transfer_calibrate
from ..calibrate.drift import (PEER_MIN_ALARMS, PEER_MONITOR, CusumMonitor,
                               peer_relative)

SEEDS = (20261010, 7, 19, 101, 2027)
ALLOWANCES = (0.5, 0.75, 1.0)
INTERVALS = (5.0, 8.0, 10.0, 12.0, 15.0, 20.0)
WARM_UPS = (168, 336)
COOLDOWN = 168
MIN_ALARMS = (1, 2)
MODES = ("absolute", "peer")


def _residuals(t: twin.DigitalTwin, nodes: Sequence[grid.Node],
               threshold: float) -> tuple[dict[str, pd.Series], dict[str, bool]]:
    """Post-fit residuals and drift labels for live non-dead nodes.

    Rebuilds the calibrate_all residual definition without the pipeline's
    peer-relative quarantine side effect, so absolute and peer modes share
    the same underlying residual cloud.
    """
    donors = list(nodes[:2])
    donor_models: dict[str, CalibrationModel] = {}
    cut = None
    abs_resid: dict[str, pd.Series] = {}
    for node in donors:
        truth, raw = t.truth(node), t.raw(node)
        cut = int(len(truth) * 0.6)
        model = CalibrationModel(target="pm25").fit(raw.iloc[:cut],
                                                    truth["pm25"].iloc[:cut])
        donor_models[node.id] = model
        cal = model.predict(raw)
        abs_resid[node.id] = (cal["value"] - truth["pm25"]).iloc[cut:]
    for i, node in enumerate(nodes[len(donors):]):
        truth, raw = t.truth(node), t.raw(node)
        donor = donors[i % len(donors)]
        try:
            model, _ = transfer_calibrate(raw.iloc[:cut], t.raw(donor).iloc[:cut],
                                          donor_models[donor.id])
        except Exception:  # noqa: BLE001
            continue
        cal = model.predict(raw)
        abs_resid[node.id] = (cal["value"] - truth["pm25"]).iloc[cut:]
    health = t.health()
    labels = {}
    kept = {}
    for nid, series in abs_resid.items():
        if bool(health.loc[nid, "dead"]):
            continue
        kept[nid] = series
        labels[nid] = float(health.loc[nid, "drift_fraction"]) > 0.0
    return kept, labels


def _score(series_by_node: Mapping[str, pd.Series], labels: Mapping[str, bool],
           *, allowance: float, interval: float, warm_up: int, cooldown: int,
           min_alarms: int) -> dict[str, object]:
    tp = fp = tn = fn = 0
    ttds: list[float] = []
    window = None
    for nid, series in series_by_node.items():
        if series is None or series.empty:
            continue
        if window is None:
            window = float(len(series))
        monitor = CusumMonitor(allowance=allowance, interval=interval,
                               warm_up=warm_up, cooldown=cooldown)
        alarms = monitor.feed(series.to_numpy(), series.index)
        alarmed = len(alarms) >= min_alarms
        drifting = bool(labels.get(nid, False))
        if drifting and alarmed:
            tp += 1
        elif drifting and not alarmed:
            fn += 1
        elif (not drifting) and alarmed:
            fp += 1
        else:
            tn += 1
        if drifting and alarms:
            ttds.append((alarms[0].at - series.index[0]).total_seconds() / 3600.0)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "sensitivity": sens, "specificity": spec,
        "ttd_hours_mean": float(np.mean(ttds)) if ttds else None,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "window_hours": window,
        "n_drifting": tp + fn, "n_clean": tn + fp,
    }


def _select(rows: list[dict[str, object]]) -> dict[str, object]:
    """Registered selection: meet H1 if possible, else best min(sens/0.75, spec/0.90)."""
    def key(r: dict[str, object]) -> tuple:
        sens = float(r["sensitivity_mean"])
        spec = float(r["specificity_mean"])
        meets = sens >= 0.75 and spec >= 0.90
        return (1 if meets else 0, min(sens / 0.75, spec / 0.90), sens + spec)

    return max(rows, key=key)


def _synthetic_clean_ok(setting: Mapping[str, object], *, hours: int = 800,
                        seeds: Sequence[int] = (1, 2, 3, 4, 5)) -> dict[str, object]:
    """H3: i.i.d. Gaussian peer-relative residual must not quarantine."""
    quarantined = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2026-09-01", periods=hours, freq="h")
        series = pd.Series(rng.normal(0.0, 2.0, hours), index=idx)
        monitor = CusumMonitor(
            allowance=float(setting["allowance"]),
            interval=float(setting["interval"]),
            warm_up=int(setting["warm_up"]),
            cooldown=int(setting["cooldown"]))
        alarms = monitor.feed(series.to_numpy(), series.index)
        if len(alarms) >= int(setting["min_alarms"]):
            quarantined += 1
    return {"seeds": len(seeds), "quarantined": quarantined,
            "within_bound": quarantined == 0}


def run(hourly, site, nodes: Sequence[grid.Node], *, threshold: float = 15.0,
        seeds: Sequence[int] = SEEDS,
        log=print) -> dict[str, object]:
    grid_rows: list[dict[str, object]] = []
    # Cache residuals per seed once.
    cached: dict[int, tuple[dict[str, pd.Series], dict[str, bool]]] = {}
    for seed in seeds:
        log(f"[drift_monitor] residuals for seed {seed}")
        t = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig(seed=int(seed)))
        cached[int(seed)] = _residuals(t, nodes, threshold)

    for mode in MODES:
        for allowance in ALLOWANCES:
            for interval in INTERVALS:
                if interval <= allowance:
                    continue
                for warm_up in WARM_UPS:
                    for min_alarms in MIN_ALARMS:
                        sens_s, spec_s, ttd_s = [], [], []
                        for seed in seeds:
                            abs_resid, labels = cached[int(seed)]
                            series = (peer_relative(abs_resid) if mode == "peer"
                                      else abs_resid)
                            one = _score(series, labels, allowance=allowance,
                                         interval=interval, warm_up=warm_up,
                                         cooldown=COOLDOWN, min_alarms=min_alarms)
                            sens_s.append(one["sensitivity"])
                            spec_s.append(one["specificity"])
                            if one["ttd_hours_mean"] is not None:
                                ttd_s.append(one["ttd_hours_mean"])
                        row = {
                            "mode": mode, "allowance": allowance,
                            "interval": interval, "warm_up": warm_up,
                            "cooldown": COOLDOWN, "min_alarms": min_alarms,
                            "sensitivity_mean": float(np.mean(sens_s)),
                            "sensitivity_min": float(np.min(sens_s)),
                            "specificity_mean": float(np.mean(spec_s)),
                            "specificity_min": float(np.min(spec_s)),
                            "ttd_hours_mean": float(np.mean(ttd_s)) if ttd_s else None,
                            "meets_h1": bool(np.mean(sens_s) >= 0.75
                                             and np.mean(spec_s) >= 0.90),
                            "window_hours": next(iter(cached.values()))[0]
                            and len(next(iter(next(iter(cached.values()))[0].values()))),
                        }
                        grid_rows.append(row)

    selected = _select(grid_rows)
    window = float(selected.get("window_hours") or 0.0)
    h2_bound = window / 2.0 if window else None
    h3 = _synthetic_clean_ok(selected)
    return {
        "seeds": list(seeds),
        "grid_size": len(grid_rows),
        "modes": list(MODES),
        "selected": selected,
        "n_meeting_h1": int(sum(1 for r in grid_rows if r["meets_h1"])),
        "H1_setting_exists": {
            "within_bound": selected["meets_h1"],
            "n_meeting": int(sum(1 for r in grid_rows if r["meets_h1"])),
            "bound_sens": 0.75, "bound_spec": 0.90,
        },
        "H2_ttd": {
            "ttd_hours_mean": selected["ttd_hours_mean"],
            "window_hours": window, "bound": h2_bound,
            "within_bound": bool(selected["ttd_hours_mean"] is not None
                                 and h2_bound is not None
                                 and selected["ttd_hours_mean"] < h2_bound),
        },
        "H3_synthetic_clean": h3,
        "pipeline_defaults": {"peer_monitor": dict(PEER_MONITOR),
                              "min_alarms": PEER_MIN_ALARMS},
        "top": sorted(grid_rows,
                      key=lambda r: (r["meets_h1"],
                                     min(r["sensitivity_mean"] / 0.75,
                                         r["specificity_mean"] / 0.90),
                                     r["sensitivity_mean"] + r["specificity_mean"]),
                      reverse=True)[:12],
        "note": "Pipeline uses peer-relative residuals; absolute mode is reported for contrast.",
    }
