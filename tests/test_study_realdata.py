import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from setu.errors import SetuError
from setu.io import zenodo
from setu.study import realdata


def test_a_file_that_does_not_match_its_pin_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("SETU_OFFLINE", "1")
    d = tmp_path / "zenodo-1"
    d.mkdir()
    (d / "a.csv").write_text("x")
    good = hashlib.sha256(b"x").hexdigest()
    assert zenodo.ensure("1", {"a.csv": good}, directory=tmp_path) == d
    with pytest.raises(zenodo.DatasetError, match="does not match"):
        zenodo.ensure("1", {"a.csv": "0" * 64}, directory=tmp_path)


def test_a_missing_file_offline_is_an_error_not_a_download(tmp_path, monkeypatch):
    monkeypatch.setenv("SETU_OFFLINE", "1")
    with pytest.raises(zenodo.DatasetError, match="SETU_OFFLINE"):
        zenodo.ensure("1", {"b.csv": "0" * 64}, directory=tmp_path)


def test_every_sensor_has_a_reference_file_and_the_pins_cover_them():
    assert set(realdata.PAIRING.values()) <= set(realdata.FILES)
    assert {f"ari-{s}.csv" for s in realdata.PAIRING} <= set(realdata.FILES)
    assert all(len(h) == 64 for h in realdata.FILES.values())


def test_the_alignment_lag_uses_only_the_first_training_block():
    idx = pd.date_range("2022-03-01", periods=500, freq="h", tz=None)
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.gamma(2.0, 8.0, 500), index=idx)
    sensor = ref.shift(1, freq="h").reindex(idx)            # the sensor lags the reference by 1 h
    sensor = sensor.fillna(0.0)
    assert realdata.choose_lag(sensor, ref) == 1
    # Corrupting the held-out tail must not change the choice.
    tail_corrupted = sensor.copy()
    tail_corrupted.iloc[300:] = rng.normal(size=200)
    assert realdata.choose_lag(tail_corrupted, ref) == 1


def test_sensor_readings_need_enough_samples_per_hour(tmp_path):
    rows = ["valid_at,pm2p5,relative_humidity,temperature,pressure,wind_speed,cloud_coverage"]
    for m in (0, 15, 30, 45):
        rows.append(f"2022-03-01 10:{m:02d}:00,10,50,10,1000,1,0")
    rows.append("2022-03-01 11:00:00,10,50,10,1000,1,0")        # one reading only
    (tmp_path / "s.csv").write_text("\n".join(rows))
    h = realdata._sensor_hourly(tmp_path / "s.csv")
    assert list(h.index.hour) == [10]


def test_the_committed_real_data_result_names_its_limits():
    from setu.report import RESULTS_DIR
    path = RESULTS_DIR / "study" / "realdata.json"
    if not path.exists():
        pytest.skip("no committed real-data result")
    import json
    d = json.loads(path.read_text())
    assert d["dataset"]["doi"] == "10.5281/zenodo.10037781" and len(d["dataset"]["sensors"]) == 5
    assert all(c["p_floor"] == 0.0625 for c in d["contrasts"].values())
    assert "says nothing about attribution" in d["note"]
