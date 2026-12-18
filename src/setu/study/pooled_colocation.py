"""Pooled humidity-correction check across pinned co-location datasets (X014).

Loads every SHA-256-pinned dataset in `setu.io.zenodo.DATASETS`, scores raw
and humidity-only MAE against the published reference where RH is available,
and reports the registered H1–H3 bounds. Does not invent an Indian series.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..io import zenodo
from ..metrics import mae
from ..twin import growth_factor
from . import realdata as rd

MIE_RATIO = 0.59
BASE_RATIO = 0.36
HUMIDITY_B = 0.20


def _casari_units(directory: Path | None) -> list[dict[str, object]]:
    loaded = rd.load(directory=directory)
    out = []
    for sid, body in loaded.items():
        frame = body["frame"]
        raw = frame["pm25"].to_numpy()
        ref = frame["ref"].to_numpy()
        rh = frame["rh"].to_numpy()
        humid = raw / np.asarray(growth_factor(pd.Series(rh), HUMIDITY_B), dtype=float)
        out.append({
            "dataset": "casari_sps30_turin",
            "unit": f"sps30-{sid}",
            "sensor_family": "SPS30",
            "hours": int(len(frame)),
            "has_rh": True,
            "mae_raw": float(mae(ref, raw)),
            "mae_humidity": float(mae(ref, humid)),
        })
    return out


def _si_pms_units(directory: Path | None) -> list[dict[str, object]]:
    d = zenodo.ensure_dataset("si_pms5003_calgary", directory=directory)
    df = pd.read_csv(d / "RH_T_Rolling.csv").dropna()
    df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])
    raw = df["PM_Sesnor"].to_numpy(dtype=float)
    ref = df["PM_AirShed"].to_numpy(dtype=float)
    rh = df["RH_Sensor"].to_numpy(dtype=float)
    humid = raw / np.asarray(growth_factor(pd.Series(rh), HUMIDITY_B), dtype=float)
    return [{
        "dataset": "si_pms5003_calgary",
        "unit": "pms5003-calgary",
        "sensor_family": "PMS5003",
        "hours": int(len(df)),
        "has_rh": True,
        "mae_raw": float(mae(ref, raw)),
        "mae_humidity": float(mae(ref, humid)),
    }]


def _madrid_units(directory: Path | None) -> list[dict[str, object]]:
    d = zenodo.ensure_dataset("madrid_hyperlocal", directory=directory)
    out = []
    for name in ("EscuelasAguirre.csv", "CuatroCaminos.csv", "MobileUnit.csv"):
        df = pd.read_csv(d / name)
        raw = df["PM2.5"].to_numpy(dtype=float)
        ref = df["PM2.5_Reference"].to_numpy(dtype=float)
        rh_col = "HUMIDITY_AMB" if "HUMIDITY_AMB" in df.columns else "HUMIDITY_INT"
        rh = df[rh_col].to_numpy(dtype=float)
        # RH may be fraction or percent; Madrid ambient is percent (0–100).
        rh_pct = np.where(rh <= 1.5, rh * 100.0, rh)
        humid = raw / np.asarray(growth_factor(pd.Series(rh_pct), HUMIDITY_B), dtype=float)
        site = name.replace(".csv", "")
        out.append({
            "dataset": "madrid_hyperlocal",
            "unit": f"madrid-{site}",
            "sensor_family": "hyperlocal_iot",
            "hours": int(len(df)),
            "has_rh": True,
            "mae_raw": float(mae(ref, raw)),
            "mae_humidity": float(mae(ref, humid)),
        })
    return out


def _pyonair_units(directory: Path | None) -> list[dict[str, object]]:
    """Short fire event: raw MAE only (no RH in the sensor file)."""
    d = zenodo.ensure_dataset("pyonair_southampton_fire", directory=directory)
    sens = pd.read_csv(d / "SPS_PMS_fire.csv")
    sens["date"] = pd.to_datetime(sens["date"])
    ref = pd.read_csv(d / "fidas_15min.csv")
    ref["date"] = pd.to_datetime(ref["date"])
    ref_h = ref.set_index("date")["PM2.5"].resample("h").mean()
    out = []
    for sensor, g in sens.groupby("sensor"):
        hourly = g.set_index("date")["pm25"].resample("h").mean()
        joined = pd.concat([hourly.rename("pm25"), ref_h.rename("ref")],
                           axis=1).dropna()
        if len(joined) < 3:
            continue
        family = "PMS5003" if "PMS" in str(sensor).upper() else "SPS030"
        out.append({
            "dataset": "pyonair_southampton_fire",
            "unit": str(sensor),
            "sensor_family": family,
            "hours": int(len(joined)),
            "has_rh": False,
            "mae_raw": float(mae(joined["ref"].to_numpy(),
                                 joined["pm25"].to_numpy())),
            "mae_humidity": None,
        })
    return out


LOADERS: dict[str, Callable[[Path | None], list[dict[str, object]]]] = {
    "casari_sps30_turin": _casari_units,
    "si_pms5003_calgary": _si_pms_units,
    "madrid_hyperlocal": _madrid_units,
    "pyonair_southampton_fire": _pyonair_units,
}


def run(*, directory: Path | None = None) -> dict[str, object]:
    units: list[dict[str, object]] = []
    errors: dict[str, str] = {}
    for name, loader in LOADERS.items():
        try:
            units.extend(loader(directory))
        except Exception as exc:  # noqa: BLE001 - one missing dataset must not kill the pool
            errors[name] = f"{type(exc).__name__}: {exc}"

    with_rh = [u for u in units if u.get("has_rh") and u.get("mae_humidity") is not None]
    helped = [u for u in with_rh if float(u["mae_humidity"]) < float(u["mae_raw"])]
    h1_ok = bool(with_rh) and (len(helped) / len(with_rh) >= 0.5)

    sps_help = [u for u in helped if str(u["sensor_family"]).startswith("SPS")]
    pms_help = [u for u in helped if u["sensor_family"] == "PMS5003"]
    h2_ok = bool(sps_help) and bool(pms_help)

    ratios = [float(u["mae_humidity"]) / float(u["mae_raw"])
              for u in with_rh if float(u["mae_raw"]) > 0]
    mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
    h3_ok = bool(ratios) and abs(mean_ratio - MIE_RATIO) < abs(mean_ratio - BASE_RATIO)

    return {
        "catalog": zenodo.catalog(),
        "units": units,
        "n_units": len(units),
        "n_with_rh": len(with_rh),
        "load_errors": errors,
        "india_search": {
            "found": False,
            "note": ("Zenodo search for India/Delhi SPS30 or PMS5003 co-location "
                     "with a usable open reference series returned no suitable "
                     "record for this registration."),
        },
        "H1_humidity_helps_majority": {
            "helped": len(helped),
            "with_rh": len(with_rh),
            "fraction": round(len(helped) / max(len(with_rh), 1), 4),
            "within_bound": h1_ok,
        },
        "H2_sps_and_pms_each_helped": {
            "sps_units_helped": [u["unit"] for u in sps_help],
            "pms_units_helped": [u["unit"] for u in pms_help],
            "within_bound": h2_ok,
        },
        "H3_ratio_nearer_mie": {
            "mean_humidity_over_raw": round(mean_ratio, 4) if ratios else None,
            "mie_ratio": MIE_RATIO,
            "base_ratio": BASE_RATIO,
            "within_bound": h3_ok,
        },
    }
