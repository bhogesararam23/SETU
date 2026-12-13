"""From five-minute frames to the hourly rows the models were built on.

Everything downstream (calibration, attribution, the response gates) was
developed on hourly data, so a node's frames are reduced to the same cadence
here, once, with rules a reviewer can read:

* a frame the node itself flagged as untrustworthy never enters an average;
* an hour with too few good frames is dropped, not interpolated;
* wind direction is averaged as a vector, because the mean of 350 and 10 is 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import COUNT_BINS, MASS

#: Flags that remove a frame from the average. `saturated_inlet`, `low_power`
#: and `no_humidity` keep the frame but are carried through to the hour.
EXCLUDING = frozenset({"all_zero", "sps_down", "tamper", "pm25_exceeds_pm10",
                       "pm1_exceeds_pm25", "counts_not_cumulative"})

MEAN_COLS = (*MASS, *COUNT_BINS, "rh", "temp_c", "pressure_hpa", "wind_speed_ms")


def usable(frames: pd.DataFrame) -> pd.Series:
    """Boolean mask of frames allowed into an average."""
    if frames.empty:
        return pd.Series([], dtype=bool, index=frames.index)
    flags = frames["flags"].fillna("").str.split(",")
    return flags.apply(lambda fs: EXCLUDING.isdisjoint(f for f in fs if f))


def to_hourly(frames: pd.DataFrame, min_frames: int = 3,
              tz: str = "UTC") -> pd.DataFrame:
    """Hourly means of a node's frames, indexed by hour start in `tz`.

    Hours are cut on the *site's* clock, not UTC: India is UTC+5:30, so a UTC
    hour straddles two local ones and would never line up with the background
    series the models are joined to.

    Adds `n_frames` (good frames in the hour), `n_flagged` (frames excluded),
    and `has_counts` (whether the number bins were reported at all, since a
    basic-configuration node has no PMS5003 and cannot be attributed).
    """
    cols = [*MEAN_COLS, "wind_dir_deg", "n_frames", "n_flagged", "has_counts"]
    if frames.empty:
        return pd.DataFrame(columns=cols,
                            index=pd.DatetimeIndex([], tz=tz, name="hour"))
    frames = frames.set_axis(frames.index.tz_convert(tz))
    ok = usable(frames)
    good = frames[ok]
    hour_all = frames.index.floor("h")
    n_flagged = (~ok).groupby(hour_all).sum()
    if good.empty:
        return to_hourly(frames.iloc[0:0], min_frames, tz)
    hour = good.index.floor("h")
    g = good.groupby(hour)
    out = g[list(MEAN_COLS)].mean()
    out["n_frames"] = g.size()
    # Vector mean of wind direction, weighted by speed so a calm hour with a
    # noisy vane does not outvote a steady one.
    theta = np.deg2rad(good["wind_dir_deg"].astype(float))
    w = good["wind_speed_ms"].astype(float).fillna(0.0).clip(lower=0.1)
    u = (np.sin(theta) * w).groupby(hour).sum()
    v = (np.cos(theta) * w).groupby(hour).sum()
    deg = np.rad2deg(np.arctan2(u, v)) % 360.0
    has_dir = good["wind_dir_deg"].notna().groupby(hour).any()
    out["wind_dir_deg"] = deg.where(has_dir)
    out["has_counts"] = good[list(COUNT_BINS)].notna().all(axis=1).groupby(hour).all()
    out["n_flagged"] = n_flagged.reindex(out.index).fillna(0).astype(int)
    out = out[out["n_frames"] >= min_frames]
    out.index.name = "hour"
    return out[cols]


def to_model_bins(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add the differential number bins the attribution model was trained on.

    The PMS5003 reports cumulative counts (`gt0.5` = everything above 0.5 um).
    The twin, and so the classifier, uses bins labelled by their *upper* cut:
    `n0.5` is [0.3, 0.5), `n1.0` is [0.5, 1.0) and so on. The sensor cannot see
    below 0.3 um, so `n0.3` ([0.15, 0.3) in the twin) is unobservable and is
    set to zero; `field.models.train_attribution` zeroes it in training too, so
    the model never learns from a channel the field cannot supply.

    Differences of hourly means equal means of differences (the operation is
    linear), and a small negative from counting noise is clipped to zero.
    """
    out = hourly.copy()
    g = {k: out[f"gt{k}"] for k in ("0.3", "0.5", "1.0", "2.5", "5.0", "10.0")}
    out["n0.3"] = 0.0
    out["n0.5"] = (g["0.3"] - g["0.5"]).clip(lower=0.0)
    out["n1.0"] = (g["0.5"] - g["1.0"]).clip(lower=0.0)
    out["n2.5"] = (g["1.0"] - g["2.5"]).clip(lower=0.0)
    out["n5.0"] = (g["2.5"] - g["5.0"]).clip(lower=0.0)
    out["n10.0"] = (g["5.0"] - g["10.0"]).clip(lower=0.0)
    return out
