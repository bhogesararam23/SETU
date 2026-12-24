"""Fault injection in the simulated fleet, and reading the faults back out.

Each test injects one fault into the frames the way the real failure would
appear on the wire, puts the frames through the unchanged ingest path, and
checks that `setu doctor` and the field API name the fault from stored data.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from setu import cli
from setu.api import server
from setu.api.field import FieldServices
from setu.config import load_site
from setu.field import simulate
from setu.field.auth import OperatorAuth
from setu.field.doctor import run_checks
from setu.field.faults import detect
from setu.field.schema import parse_frame
from setu.field.settings import Settings
from setu.io import openmeteo as om
from setu.io.cache import HttpCache

SNAPSHOT = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def background():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
    return site, hourly, hourly.index[-1]


def _docs(background, hours=12, nodes=1, **kwargs):
    site, hourly, end = background
    return list(simulate.frames_for(hourly, site, node_count=nodes, hours=hours,
                                    end=end, **kwargs))


def _seed_store(store, background, hours=96, nodes=5):
    """Add simulated frames with simulated arrival times, like `setu seed`."""
    docs = _docs(background, hours=hours, nodes=nodes,
                 faults=simulate.fault_plan(nodes))
    site, hourly, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() \
        + timedelta(minutes=55)
    arrivals: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for doc in docs:
        ts = pd.Timestamp(doc["ts"])
        max_ts, flush_at = arrivals.get(doc["node"], (None, None))
        if max_ts is not None and ts < max_ts:
            received = flush_at
        else:
            received = ts + pd.Timedelta(seconds=30)
            if max_ts is None or ts > max_ts:
                max_ts, flush_at = ts, received
            arrivals[doc["node"]] = (max_ts, flush_at)
        store.add_frame(parse_frame(doc, now), received_at=received)
    return now


def test_reboot_loop_restarts_the_sequence_without_a_flag(background):
    docs = _docs(background, hours=12, nodes=1, faults={0: "reboot_loop"})
    seqs = [d["seq"] for d in docs]
    resets = sum(1 for a, b in zip(seqs, seqs[1:]) if b < a)
    assert resets >= 2
    assert max(seqs) == 12 and max(d["uptime_s"] for d in docs) == 12 * 300
    now = background[2].tz_localize(background[0].timezone).tz_convert("UTC") \
        .to_pydatetime() + timedelta(minutes=55)
    assert all(parse_frame(d, now).flags == () for d in docs)


def test_outage_flood_sends_the_buffered_window_at_the_end(background):
    clean = _docs(background, hours=48, nodes=1)
    faulty = _docs(background, hours=48, nodes=1,
                   faults={0: "outage_flood"}, outage_hours=24)
    assert len(faulty) == len(clean)
    assert sorted(d["ts"] for d in faulty) == sorted(d["ts"] for d in clean)
    times = pd.DatetimeIndex([pd.Timestamp(d["ts"]) for d in faulty])
    reversals = [i for i in range(1, len(times)) if times[i] < times[i - 1]]
    assert reversals, "the held window must come after the frames that follow it"
    burst = faulty[reversals[0]:]
    assert len(burst) >= 200
    assert (pd.Timestamp(burst[-1]["ts"]) - pd.Timestamp(burst[0]["ts"])
            ).total_seconds() / 3600 >= 20.0


def test_clock_skew_shifts_every_timestamp_by_the_fixed_offset(background):
    clean = _docs(background, hours=6, nodes=1)
    skewed = _docs(background, hours=6, nodes=1,
                   faults={0: "clock_skew"}, skew_minutes=-8.0)
    diffs = {pd.Timestamp(b["ts"]) - pd.Timestamp(a["ts"])
             for a, b in zip(clean, skewed)}
    assert diffs == {pd.Timedelta(minutes=-8)}


def test_stuck_vane_holds_one_direction_while_wind_continues(background):
    docs = _docs(background, hours=12, nodes=1, faults={0: "stuck_vane"})
    assert {d["met"]["wind_dir_deg"] for d in docs} == {250.0}
    fast = [d["met"]["wind_speed_ms"] for d in docs
            if d["met"]["wind_speed_ms"] >= 0.5]
    assert len(fast) > 12 and len(set(fast)) > 5


def test_a_clean_fleet_shows_no_fault(background):
    from setu.field.store import Store
    store = Store(":memory:")
    site, _, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() \
        + timedelta(minutes=55)
    for doc in _docs(background, hours=48, nodes=5):
        store.add_frame(parse_frame(doc, now),
                        received_at=pd.Timestamp(doc["ts"]) + pd.Timedelta(seconds=30))
    assert detect(store, now=now) == []


def test_each_injected_fault_is_named_from_stored_frames(background):
    from setu.field.store import Store
    store = Store(":memory:")
    now = _seed_store(store, background)
    found: dict[str, set[str]] = {}
    for f in detect(store, now=now):
        found.setdefault(f.node, set()).add(f.fault)
    assert found == {
        "rajkot-00": {"reboot_loop"},
        "rajkot-01": {"outage_flood"},
        "rajkot-02": {"clock_skew"},
        "rajkot-03": {"stuck_vane"},
    }


def test_doctor_warns_about_faults_in_the_fleet(background, tmp_path):
    from setu.field.store import Store
    db = tmp_path / "setu.db"
    store = Store(db)
    now = _seed_store(store, background)
    store.close()
    checks = run_checks(Settings(state_dir=tmp_path, db_path=db), now=now)
    fault = next(c for c in checks if c["check"] == "fleet_faults")
    assert fault["status"] == "warn"
    for name in ("reboot_loop", "outage_flood", "clock_skew", "stuck_vane"):
        assert name in fault["detail"]


def test_the_field_api_shows_faults_per_node(tmp_path):
    TestClient = pytest.importorskip("fastapi.testclient").TestClient
    from setu.field.store import Store
    now = datetime.now(UTC).replace(microsecond=0)
    store = Store(tmp_path / "setu.db")
    for node, direction in (("stuck", 250.0), ("clean", None)):
        for i in range(96):                      # 8 h at 5-minute cadence
            at = now - timedelta(minutes=5 * (96 - i))
            doc = {
                "schema": "setu.node.v1", "node": node, "seq": i + 1,
                "ts": at.strftime("%Y-%m-%dT%H:%M:%SZ"), "uptime_s": (i + 1) * 300,
                "health": 0b1111, "battery_mv": 3900,
                "raw": {"pm1": 8.0, "pm25": 14.0, "pm4": 20.0, "pm10": 31.0},
                "met": {"rh": 60.0, "temp_c": 30.0, "pressure_hpa": 1005.0,
                        "wind_speed_ms": 2.0,
                        "wind_dir_deg": direction if direction is not None
                        else float((i * 37) % 360)},
            }
            store.add_frame(parse_frame(doc, now),
                            received_at=at + timedelta(seconds=30))
    app = server.build_app("rajkot", field=FieldServices(
        store=store, operators=OperatorAuth(tmp_path / "ops.json")))
    client = TestClient(app)
    fleet = {n["node"]: n for n in client.get("/api/v1/fleet").json()["nodes"]}
    assert [f["fault"] for f in fleet["stuck"]["faults"]] == ["stuck_vane"]
    assert "held at 250" in fleet["stuck"]["faults"][0]["detail"]
    assert fleet["clean"]["faults"] == []


def test_cli_seed_faults_then_doctor_shows_them(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SETU_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    monkeypatch.setenv("SETU_DEVICE_SECRET", "f" * 32)
    monkeypatch.delenv("SETU_OPERATOR_TOKENS", raising=False)
    monkeypatch.delenv("SETU_DB", raising=False)
    assert cli.main(["seed", "--faults", "--nodes", "4", "--hours", "48"]) == 0
    out = capsys.readouterr().out
    assert "injected faults" in out and "reboot_loop" in out
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "[warn] fleet_faults" in out
    for name in ("reboot_loop", "outage_flood", "clock_skew", "stuck_vane"):
        assert name in out


def test_duplicate_reorder_repeats_a_share_of_frames_and_shuffles_delivery(background):
    clean = _docs(background, hours=12, nodes=1)
    noisy = _docs(background, hours=12, nodes=1, faults={0: "duplicate_reorder"})
    key = lambda d: (d["node"], d["seq"], d["ts"])      # noqa: E731
    assert {key(d) for d in noisy} == {key(d) for d in clean}      # nothing invented, nothing lost
    extra = len(noisy) - len(clean)
    assert 0.1 * len(clean) < extra < 0.3 * len(clean)
    assert [key(d) for d in noisy] != sorted(key(d) for d in noisy)  # delivery order is shuffled


def test_duplicate_reorder_does_not_change_another_nodes_frames(background):
    clean = _docs(background, hours=6, nodes=2)
    mixed = _docs(background, hours=6, nodes=2, faults={0: "duplicate_reorder"})
    other = lambda ds: [d for d in ds if d["node"].endswith("-01")]    # noqa: E731
    assert other(clean) == other(mixed)


def test_the_default_fault_plan_is_unchanged_and_excludes_it():
    assert simulate.fault_plan(8) == {0: "reboot_loop", 1: "outage_flood",
                                      2: "clock_skew", 3: "stuck_vane"}
    assert "duplicate_reorder" in simulate.GENERATOR_FAULTS
    assert "duplicate_reorder" not in simulate.FAULT_NAMES


def test_a_duplicated_frame_is_stored_once(background):
    from setu.field.store import Store
    docs = _docs(background, hours=3, nodes=1, faults={0: "duplicate_reorder"})
    store = Store(":memory:")
    accepted = sum(store.add_frame(parse_frame(d, pd.Timestamp(d["ts"]).to_pydatetime()
                                               + timedelta(minutes=1)))
                   for d in docs)
    distinct = len({(d["node"], d["seq"], d["ts"]) for d in docs})
    assert accepted == distinct < len(docs)


def test_reordered_delivery_is_not_read_as_a_clock_offset(background):
    """#36: reordering raises a node's median arrival lag by minutes; a clock offset
    shifts every frame's lag. The lag signal is a low quantile, so only the latter
    is named."""
    from setu.field.store import Store
    site, hourly, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() + timedelta(minutes=55)

    def named(faults):
        store = Store(":memory:")
        from setu.study.fleet_faults import ingest
        ingest(store, _docs(background, hours=48, nodes=4, faults=faults), now)
        return {(f.node, f.fault) for f in detect(store, now=now)}

    assert ("rajkot-00", "clock_skew") not in named({0: "duplicate_reorder"})
    assert ("rajkot-00", "clock_skew") in named({0: "clock_skew"})


def test_the_old_median_signal_is_still_available_and_misnames_reordering(background):
    from setu.field.store import Store
    from setu.study.fleet_faults import ingest
    site, hourly, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() + timedelta(minutes=55)
    store = Store(":memory:")
    ingest(store, _docs(background, hours=48, nodes=4, faults={0: "duplicate_reorder"}), now)
    old = {(f.node, f.fault) for f in detect(store, now=now, lag_quantile=0.5)}
    assert ("rajkot-00", "clock_skew") in old


def test_the_stuck_vane_direction_is_a_generator_parameter(background):
    docs = _docs(background, hours=8, nodes=1, faults={0: "stuck_vane"}, stuck_vane_deg=90.0)
    assert {d["met"]["wind_dir_deg"] for d in docs} == {90.0}


def test_true_emission_time_survives_a_clock_skew_but_not_onto_the_wire(background):
    site, hourly, end = background
    pairs = list(simulate.frames_with_true_time(hourly, site, node_count=1, hours=3, end=end,
                                                faults={0: "clock_skew"}, skew_minutes=-8.0))
    assert pairs
    for doc, true_ts in pairs:
        assert "_true_ts" not in doc
        assert (pd.Timestamp(true_ts) - pd.Timestamp(doc["ts"])).total_seconds() == 480.0


def test_the_public_stream_is_unchanged_by_carrying_the_true_time(background):
    site, hourly, end = background
    plain = list(simulate.frames_for(hourly, site, node_count=2, hours=3, end=end))
    paired = [d for d, _ in simulate.frames_with_true_time(hourly, site, node_count=2, hours=3, end=end)]
    assert plain == paired and all("_true_ts" not in d for d in plain)


def test_true_time_follows_a_frame_through_every_fault(background):
    site, hourly, end = background
    for fault in simulate.GENERATOR_FAULTS:
        pairs = list(simulate.frames_with_true_time(hourly, site, node_count=1, hours=12,
                                                    end=end, faults={0: fault}))
        assert pairs and all(isinstance(t, str) and t.endswith("Z") for _, t in pairs), fault


def test_arrival_from_true_time_makes_a_skewed_nodes_lag_shift(background):
    from setu.field.store import Store
    from setu.study.fleet_faults import ingest
    site, hourly, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() + timedelta(minutes=55)
    pairs = list(simulate.frames_with_true_time(hourly, site, node_count=2, hours=24, end=end,
                                                faults={0: "clock_skew"}, skew_minutes=-8.0))

    def median_lag(true_ts):
        store = Store(":memory:")
        ingest(store, [d for d, _ in pairs], now, true_ts=true_ts)
        df = store.readings("rajkot-00", "2000-01-01T00:00:00Z")
        return float((pd.to_datetime(df["received_at"], utc=True) - df.index).dt.total_seconds().median())

    assert median_lag(None) == pytest.approx(30.0)                      # blind: derived from its own ts
    assert median_lag([t for _, t in pairs]) == pytest.approx(30.0 + 480.0)


def test_a_live_clock_refuses_a_node_far_ahead_of_the_server(background):
    from setu.field.store import Store
    from setu.study.fleet_faults import ingest
    site, hourly, end = background
    now = end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime() + timedelta(minutes=55)
    pairs = list(simulate.frames_with_true_time(hourly, site, node_count=1, hours=24, end=end,
                                                faults={0: "clock_skew"}, skew_minutes=15.0))
    docs, true_ts = [d for d, _ in pairs], [t for _, t in pairs]
    live = ingest(Store(":memory:"), docs, now, skip_rejected=True, true_ts=true_ts, live_clock=True)
    batch = ingest(Store(":memory:"), docs, now, skip_rejected=True, true_ts=true_ts)
    assert live["rejected"] > 0.9 * len(docs) and batch["rejected"] < 0.05 * len(docs)
