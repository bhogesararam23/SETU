"""Pooled co-location loaders on synthetic CSVs."""


import pandas as pd

from setu.study import pooled_colocation
from setu.twin import humidity_corrected


def test_humidity_corrected_reduces_high_rh_readings():
    pm = [20.0, 20.0]
    rh = [80.0, 20.0]
    out = humidity_corrected(pm, rh, 0.20)
    assert out[0] < pm[0]
    assert abs(out[1] - pm[1]) < abs(out[0] - pm[0])


def test_si_loader_scores_synthetic_calgary_csv(tmp_path, monkeypatch):
    d = tmp_path / "zenodo-3473833"
    d.mkdir()
    idx = pd.date_range("2018-12-08", periods=60, freq="h")
    df = pd.DataFrame({
        "TimeStamp": idx,
        "PM_AirShed": 10.0,
        "PM_Sesnor": 14.0,
        "RH_Sensor": 70.0,
        "Temp_Sensor": 5.0,
    })
    df.to_csv(d / "RH_T_Rolling.csv", index=False)
    (d / "Sensor_SHARP_Rolling.csv").write_text("x")
    monkeypatch.setattr(pooled_colocation.zenodo, "ensure_dataset",
                        lambda *a, **k: d)
    units = pooled_colocation._si_pms_units(tmp_path)
    assert len(units) == 1
    assert units[0]["sensor_family"] == "PMS5003"
    assert units[0]["mae_humidity"] < units[0]["mae_raw"]


def test_madrid_loader_scores_three_sites(tmp_path, monkeypatch):
    d = tmp_path / "zenodo-8296866"
    d.mkdir()
    for name in ("EscuelasAguirre.csv", "CuatroCaminos.csv", "MobileUnit.csv"):
        pd.DataFrame({
            "date": pd.date_range("2021-07-10", periods=40, freq="h"),
            "PM2.5_Reference": 10.0,
            "PM2.5": 12.0,
            "HUMIDITY_AMB": 40.0,
            "TEMPERATURE_AMB": 25.0,
        }).to_csv(d / name, index=False)
    monkeypatch.setattr(pooled_colocation.zenodo, "ensure_dataset",
                        lambda *a, **k: d)
    units = pooled_colocation._madrid_units(tmp_path)
    assert len(units) == 3
    assert all(u["has_rh"] for u in units)


def test_pyonair_loader_splits_sensor_families(tmp_path, monkeypatch):
    d = tmp_path / "zenodo-3691933"
    d.mkdir()
    # Hourly stamps so resample('h') yields several overlapping hours with FIDAS.
    hours = pd.date_range("2019-12-02 17:00", periods=6, freq="h")
    rows = []
    for t in hours:
        for m in range(4):
            ts = t + pd.Timedelta(minutes=15 * m)
            rows.append({"date": ts, "pm25": 9.0, "sensor": "PMS5003-x", "site": "a"})
            rows.append({"date": ts, "pm25": 11.0, "sensor": "SPS030-y", "site": "a"})
    pd.DataFrame(rows).to_csv(d / "SPS_PMS_fire.csv", index=False)
    pd.DataFrame({
        "date": hours + pd.Timedelta(minutes=7),
        "PM2.5": 10.0,
    }).to_csv(d / "fidas_15min.csv", index=False)
    monkeypatch.setattr(pooled_colocation.zenodo, "ensure_dataset",
                        lambda *a, **k: d)
    units = pooled_colocation._pyonair_units(tmp_path)
    families = {u["sensor_family"] for u in units}
    assert "PMS5003" in families and "SPS030" in families
