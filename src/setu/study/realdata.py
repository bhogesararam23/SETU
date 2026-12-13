"""Calibration methods on real SPS30 sensors against a reference monitor.

Registered as X008. The dataset (Casari and Po, 2023, Zenodo 10.5281/zenodo.10037781,
CC-BY 4.0) holds five Sensirion SPS30 units placed by a sensor company next to a
regional agency's reference monitor in Turin, Italy, in two periods of 2022, with
each unit's relative humidity and temperature. It carries PM2.5 mass only: no size
bins, no coarse channel, no gases. So it tests the calibration layer and nothing
about attribution or response, and it is five sensors in one city.

Analysis details fixed before any error was computed:

* sensor readings (about every 15 minutes, UTC) are averaged to the hour, requiring
  at least 3 readings; the reference is the agency-validated PM2.5, whose
  timestamps are stated to be UTC+1 and are converted to UTC;
* the reference's stamp may mark the start or end of its hour and the stated offset
  ignores daylight saving, so the alignment lag is chosen from {-1, 0, +1} hours as
  the one with the highest correlation over the *first training block only*, per
  sensor, and then held fixed;
* the same forward-chaining folds and the same four methods as the twin study.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..calibrate.model import CalibrationModel
from ..errors import CalibrationError
from ..io import zenodo
from ..twin import growth_factor
from . import calibration_cv as cv
from .inference import contrast_family
from .stats import summarise

RECORD = "10037781"
FILES = {
    "ari-1727.csv": "ea9b0dec1bc4f49a73cd3e6b1a4d5e5e4e1d18e2f4d297b437335762d308a21c",
    "ari-1885.csv": "a887f872279959944853f20a43ba3e5b57143a09f6c78d77157b1de44c53e62c",
    "ari-1952.csv": "888524596baa0ccd83c40e7bbace18c00718d8bf7095acb8c78300df074c6bf9",
    "ari-1953.csv": "201e9fa2e40b815770a29dfe87483048f11e02c90e5f53a4971fe5295f0e6af1",
    "ari-2049.csv": "fd5cffcaf94e2c269a93ff0bb6bc8d3ec0a636317af88c66d9f9c9b2b2ab9a25",
    "rf_1.csv": "135c3b844c67c376ed2d832c7baef213765363e98275408d73f4406db5245c8e",
    "rf_2.csv": "1bca6b6273142fff7d307f08bf931733a7d3400ef0d8a28e921af814e519c17e",
}
#: Which reference file each sensor belongs to (by date coverage and the dataset
#: description: three units in the spring period, two in the autumn one).
PAIRING = {"1727": "rf_1.csv", "1952": "rf_1.csv", "1953": "rf_1.csv",
           "1885": "rf_2.csv", "2049": "rf_2.csv"}
FEATURES = ("pm25", "rh", "temp_c")
LAGS = (-1, 0, 1)


def _sensor_hourly(path: Path, min_readings: int = 3) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["valid_at"]).rename(
        columns={"pm2p5": "pm25", "relative_humidity": "rh", "temperature": "temp_c"})
    df = df.set_index("valid_at").sort_index()[["pm25", "rh", "temp_c"]]
    g = df.resample("h")
    out = g.mean()
    out = out[g.count()["pm25"] >= min_readings]
    return out.dropna()


def _reference_hourly(path: Path) -> pd.Series:
    df = pd.read_csv(path, parse_dates=["valid_at"])
    idx = df["valid_at"] - pd.Timedelta(hours=1)          # stated UTC+1 -> UTC
    s = pd.Series(df["pm2p5"].to_numpy(dtype=float), index=idx).dropna()
    return s[~s.index.duplicated()].sort_index()


def choose_lag(sensor: pd.Series, ref: pd.Series, train_frac: float = 0.4) -> int:
    """The shift of the reference (hours) that maximises correlation in the
    first training block. Uses no held-out data."""
    cut = int(len(sensor) * train_frac)
    head = sensor.iloc[:cut]
    best, best_r = 0, -2.0
    for lag in LAGS:
        r = head.corr(ref.shift(lag, freq="h").reindex(head.index))
        if np.isfinite(r) and r > best_r:
            best, best_r = lag, float(r)
    return best


def load(directory: Path | None = None) -> dict[str, dict[str, object]]:
    d = zenodo.ensure(RECORD, FILES, directory=directory)
    out: dict[str, dict[str, object]] = {}
    for sid, ref_name in PAIRING.items():
        x = _sensor_hourly(d / f"ari-{sid}.csv")
        ref = _reference_hourly(d / ref_name)
        lag = choose_lag(x["pm25"], ref)
        joined = x.join(ref.shift(lag, freq="h").rename("ref"), how="inner").dropna()
        out[sid] = {"frame": joined, "lag_hours": lag}
    return out


def _linear(raw_tr, ref_tr, raw_te) -> np.ndarray:
    X = np.column_stack([np.ones(len(raw_tr)), raw_tr["pm25"], raw_tr["rh"], raw_tr["temp_c"]])
    beta, *_ = np.linalg.lstsq(X, ref_tr.to_numpy(), rcond=None)
    Xt = np.column_stack([np.ones(len(raw_te)), raw_te["pm25"], raw_te["rh"], raw_te["temp_c"]])
    return np.clip(Xt @ beta, 0.0, None)


def evaluate_sensor(frame: pd.DataFrame, *, folds: int = 5, b: float = 0.20
                    ) -> dict[str, object]:
    raw, ref = frame[list(FEATURES)], frame["ref"]
    rows: list[dict[str, object]] = []
    pooled = {m: [] for m in cv.METHODS}
    pooled_ref: list[np.ndarray] = []
    for k, (tr, te) in enumerate(cv.forward_folds(len(raw), folds)):
        raw_tr, raw_te, ref_tr, ref_te = raw.iloc[tr], raw.iloc[te], ref.iloc[tr], ref.iloc[te].to_numpy()
        preds = {"raw": raw_te["pm25"].to_numpy(),
                 "humidity": (raw_te["pm25"] / growth_factor(raw_te["rh"], b)).to_numpy(),
                 "linear": _linear(raw_tr, ref_tr, raw_te)}
        try:
            model = CalibrationModel(target="pm25", features=FEATURES).fit(raw_tr, ref_tr)
            preds["boosted"] = model.predict(raw_te)["value"].to_numpy()
        except CalibrationError:
            pass
        pooled_ref.append(ref_te)
        for name in cv.METHODS:
            if name not in preds:
                continue
            pooled[name].append(preds[name])
            m = cv.block_metrics(ref_te, preds[name])
            if m:
                rows.append({"fold": k, "method": name, **m})
    df = pd.DataFrame(rows)
    ref_all = np.concatenate(pooled_ref)
    epa = {}
    for name, parts in pooled.items():
        if parts:
            m = cv.block_metrics(ref_all, np.concatenate(parts))
            if m:
                epa[name] = {"pooled": {k: float(v) for k, v in m.items()},
                             "meets": cv.meets_epa(m)}
    return {"by_fold": df, "pooled_epa": epa, "hours": int(len(frame)),
            "reference_mean": float(ref.mean())}


def run(directory: Path | None = None, *, folds: int = 5,
        twin_ratios: Mapping[str, float] | None = None) -> dict[str, object]:
    data = load(directory)
    per: dict[str, dict] = {}
    for sid, rec in data.items():
        res = evaluate_sensor(rec["frame"], folds=folds)
        res["lag_hours"] = rec["lag_hours"]
        per[sid] = res
    mae = {m: [] for m in cv.METHODS}
    sensors = []
    for sid, r in per.items():
        df = r["by_fold"]
        sensors.append(sid)
        for m in cv.METHODS:
            sub = df[df["method"] == m]
            mae[m].append(float(sub["mae"].mean()) if len(sub) else float("nan"))
    summary = {m: {"mae": summarise(v)} for m, v in mae.items()}
    arr = {m: np.array(v) for m, v in mae.items()}
    family = contrast_family({
        "linear_minus_raw": list(arr["linear"] - arr["raw"]),
        "linear_minus_humidity": list(arr["linear"] - arr["humidity"]),
        "boosted_minus_linear": list(arr["boosted"] - arr["linear"])})
    ratio = float(np.mean(arr["humidity"] / arr["raw"]))
    tr = twin_ratios or {}
    meets = {sid: bool(per[sid]["pooled_epa"].get("linear", {}).get("meets", {}).get("all", False))
             for sid in sensors}
    out: dict[str, object] = {
        "dataset": {"record": RECORD, "doi": "10.5281/zenodo.10037781",
                    "license": "CC-BY-4.0", "sensors": sensors,
                    "sha256": FILES},
        "sensors": {sid: {"hours": per[sid]["hours"], "lag_hours": per[sid]["lag_hours"],
                          "reference_mean_ugm3": round(per[sid]["reference_mean"], 2),
                          "mae": {m: round(mae[m][i], 4) for m in cv.METHODS},
                          "pooled_epa": per[sid]["pooled_epa"]}
                    for i, sid in enumerate(sensors)},
        "methods": summary,
        "contrasts": {name: {
            "estimate": round(float(np.mean(v)), 4), "unit": "sensor", "clusters": family[name]["n"],
            "test": f"paired sign-flip ({family[name]['method']})", "p": family[name]["p"],
            "p_floor": family[name]["floor"], "p_holm": family[name]["p_holm"],
            "holm_family": family[name]["family_size"],
            "significant_after_holm": family[name]["reject_holm"]}
            for name, v in {"linear_minus_raw": arr["linear"] - arr["raw"],
                            "linear_minus_humidity": arr["linear"] - arr["humidity"],
                            "boosted_minus_linear": arr["boosted"] - arr["linear"]}.items()},
        "humidity_lowers_mae_sensors": int(np.sum(arr["humidity"] < arr["raw"])),
        "humidity_over_raw_mae_ratio": round(ratio, 4),
        "twin_ratios": dict(tr),
        "linear_meets_epa_sensors": int(sum(meets.values())),
        "boosted_over_linear_mae": round(float(np.mean(arr["boosted"]) / np.mean(arr["linear"])), 4),
        "note": "Five sensors in one city, PM2.5 mass only. Validates the calibration "
                "layer; says nothing about attribution or response.",
    }
    return out
