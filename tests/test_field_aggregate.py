import pandas as pd

from setu.field.aggregate import to_hourly


def frames(rows):
    idx = pd.DatetimeIndex([r.pop("ts") for r in rows], tz="UTC", name="ts")
    base = dict(pm1=5.0, pm25=10.0, pm4=15.0, pm10=20.0, rh=50.0, temp_c=30.0,
                pressure_hpa=1000.0, wind_speed_ms=2.0, wind_dir_deg=0.0,
                flags="", **{f"gt{b}": 1.0 for b in
                             ("0.3", "0.5", "1.0", "2.5", "5.0", "10.0")})
    return pd.DataFrame([{**base, **r} for r in rows], index=idx)


def test_means_and_minimum_frame_count():
    f = frames([{"ts": f"2026-10-10T10:{m:02d}:00Z", "pm25": 10.0 + m}
                for m in (0, 10, 20)]
               + [{"ts": "2026-10-10T11:00:00Z"}])        # one frame only
    h = to_hourly(f, min_frames=3)
    assert list(h.index.hour) == [10]
    assert abs(h["pm25"].iloc[0] - 20.0) < 1e-9        # mean of 10, 20, 30
    assert h["n_frames"].iloc[0] == 3


def test_flagged_frames_never_enter_an_average():
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z"} for m in (0, 10, 20, 30)]
    rows[1].update(pm25=0.0, flags="all_zero")
    rows[2].update(pm25=500.0, flags="tamper")
    h = to_hourly(frames(rows), min_frames=2)
    assert h["pm25"].iloc[0] == 10.0
    assert h["n_flagged"].iloc[0] == 2 and h["n_frames"].iloc[0] == 2


def test_wind_direction_is_a_vector_mean():
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z", "wind_dir_deg": d}
            for m, d in ((0, 350.0), (10, 10.0), (20, 350.0), (30, 10.0))]
    deg = to_hourly(frames(rows)).iloc[0]["wind_dir_deg"]
    assert min(deg, 360 - deg) < 1.0


def test_a_node_without_counts_is_marked():
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z", "gt2.5": None}
            for m in (0, 10, 20)]
    assert not bool(to_hourly(frames(rows)).iloc[0]["has_counts"])


def test_empty_and_all_bad_inputs_give_an_empty_frame():
    empty = pd.DataFrame(columns=["flags"], index=pd.DatetimeIndex([], tz="UTC"))
    assert to_hourly(empty).empty
    bad = frames([{"ts": f"2026-10-10T10:{m:02d}:00Z", "flags": "sps_down"}
                  for m in (0, 10, 20)])
    assert to_hourly(bad).empty


def test_hours_are_cut_on_the_site_clock_not_utc():
    # 10:00-10:20 UTC is 15:30-15:50 in Asia/Kolkata: one local hour (15:00).
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z"} for m in (0, 10, 20)]
    h = to_hourly(frames(rows), tz="Asia/Kolkata")
    assert [str(t) for t in h.index] == ["2026-10-10 15:00:00+05:30"]
    # Frames that straddle the local hour boundary land in two bins.
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z"} for m in (20, 25, 30, 35, 40, 50)]
    assert len(to_hourly(frames(rows), min_frames=2, tz="Asia/Kolkata")) == 2


def test_cumulative_counts_become_the_models_differential_bins():
    from setu.field.aggregate import to_model_bins
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z",
             "gt0.3": 1000.0, "gt0.5": 400.0, "gt1.0": 100.0,
             "gt2.5": 20.0, "gt5.0": 5.0, "gt10.0": 1.0} for m in (0, 10, 20)]
    out = to_model_bins(to_hourly(frames(rows))).iloc[0]
    assert (out["n0.3"], out["n0.5"], out["n1.0"]) == (0.0, 600.0, 300.0)
    assert (out["n2.5"], out["n5.0"], out["n10.0"]) == (80.0, 15.0, 4.0)


def test_counting_noise_never_yields_a_negative_bin():
    from setu.field.aggregate import to_model_bins
    rows = [{"ts": f"2026-10-10T10:{m:02d}:00Z", "gt0.5": 300.0, "gt0.3": 290.0}
            for m in (0, 10, 20)]
    assert to_model_bins(to_hourly(frames(rows))).iloc[0]["n0.5"] == 0.0
