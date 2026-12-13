from datetime import datetime, timedelta, timezone

import pytest

from setu.field.schema import FrameRejected, parse_frame

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)


def frame(**over):
    doc = {
        "schema": "setu.node.v1", "node": "rajkot-07", "seq": 41,
        "ts": "2026-10-10T11:58:00Z", "health": 0b1111,
        "raw": {"pm1": 8.0, "pm25": 14.0, "pm4": 20.0, "pm10": 31.0},
        "counts": {"gt0.3": 900, "gt0.5": 300, "gt1.0": 90, "gt2.5": 12,
                   "gt5.0": 3, "gt10.0": 1},
        "met": {"rh": 61.0, "temp_c": 29.5, "pressure_hpa": 1006.0,
                "wind_speed_ms": 2.4, "wind_dir_deg": 250.0},
        "battery_mv": 3900, "uptime_s": 1234,
    }
    doc.update(over)
    return doc


def test_a_good_frame_parses_and_has_no_flags():
    f = parse_frame(frame(), NOW)
    assert f.node == "rajkot-07" and f.seq == 41
    assert f.flags == ()
    assert f.as_row()["pm25"] == 14.0 and f.as_row()["gt2.5"] == 12


@pytest.mark.parametrize("over,code", [
    ({"schema": "setu.node.v0"}, "unknown_schema"),
    ({"node": "../etc"}, "bad_node"),
    ({"seq": -1}, "bad_seq"),
    ({"seq": True}, "bad_seq"),
    ({"ts": "yesterday"}, "bad_timestamp"),
    ({"ts": "2026-10-10T11:58:00"}, "bad_timestamp"),
    ({"ts": "1970-01-01T00:00:10Z"}, "stale_timestamp"),
    ({"ts": "2031-01-01T00:00:00Z"}, "future_timestamp"),
    ({"raw": {"pm25": -3.0}}, "out_of_range"),
    ({"raw": {"pm25": "12"}}, "bad_type"),
    ({"met": {"rh": 140.0}}, "out_of_range"),
    ({"health": 999}, "bad_health"),
])
def test_malformed_frames_are_rejected_with_a_stable_code(over, code):
    with pytest.raises(FrameRejected) as err:
        parse_frame(frame(**over), NOW)
    assert err.value.code == code


def test_nan_means_not_measured_not_zero():
    f = parse_frame(frame(met={"rh": float("nan")}), NOW)
    assert f.met["rh"] is None
    assert "no_humidity" in f.flags


def test_a_dead_bench_is_kept_but_flagged():
    f = parse_frame(frame(raw={"pm1": 0, "pm25": 0, "pm4": 0, "pm10": 0},
                          health=0b1110), NOW)
    assert "all_zero" in f.flags and "sps_down" in f.flags


def test_inconsistent_masses_and_tamper_are_flagged():
    f = parse_frame(frame(raw={"pm1": 5, "pm25": 40, "pm4": 41, "pm10": 20},
                          health=0b11111), NOW)
    assert {"pm25_exceeds_pm10", "tamper"} <= set(f.flags)


def test_clock_skew_bounds_are_relative_to_the_server():
    ok = (NOW + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert parse_frame(frame(ts=ok), NOW).ts > NOW


def test_counts_that_rise_with_size_are_flagged_as_a_misparsed_frame():
    f = parse_frame(frame(counts={"gt0.3": 10, "gt0.5": 50, "gt1.0": 5, "gt2.5": 1,
                                  "gt5.0": 1, "gt10.0": 0}), NOW)
    assert "counts_not_cumulative" in f.flags
