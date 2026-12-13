"""The live cycle, end to end, on the committed upstream snapshot.

Frames come from the simulator in the real wire format, pass through the same
validation a node's POST would, and are stored; the cycle then reads them back.
"""

from datetime import datetime, timezone

from pathlib import Path

import pytest

from setu.config import load_site
from setu.field import simulate
from setu.field.cycle import FieldConfig, FieldRunner
from setu.field.schema import parse_frame
from setu.field.store import Store
from setu.io import openmeteo as om
from setu.io.cache import HttpCache

NOW = datetime(2026, 10, 10, 18, 40, tzinfo=timezone.utc)
SNAPSHOT_DAYS = 92          # the only window the committed snapshot holds
SNAPSHOT = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(autouse=True)
def _offline_on_the_snapshot(monkeypatch):
    """Every test here reads the committed upstream snapshot and nothing else."""
    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
    monkeypatch.setenv("SETU_OFFLINE", "1")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        bg, _ = om.load_hourly(site, HttpCache(), past_days=SNAPSHOT_DAYS,
                               forecast_days=0)
        store = Store(":memory:")
        for doc in simulate.frames_for(bg, site, node_count=5, hours=72,
                                       end=bg.index[-1]):
            store.add_frame(parse_frame(doc, NOW))
        cfg = FieldConfig(state_dir=tmp_path_factory.mktemp("state"),
                          background_days=SNAPSHOT_DAYS, threshold=15.0)
        runner = FieldRunner(store, cfg)
        summary = runner.run_cycle(NOW)
    return store, runner, summary


def test_every_reporting_node_is_accounted_for(world):
    store, _, summary = world
    assert summary["nodes_reporting"] == 5
    assert set(summary["nodes"]) == set(store.nodes())
    for info in summary["nodes"].values():
        assert info["state"] == "provisional"          # no reference supplied
        assert "excluded" in info or info.get("attribution") == "ok"


def test_a_cycle_dispatches_and_leaves_a_ledger(world):
    store, _, summary = world
    assert summary["observations"] > 0
    assert summary["new_dispatches"] == len(store.dispatches()) > 0
    assert summary["suppressed_new"] > 0
    d = store.dispatches()[0]
    assert d["evidence"]["evidence"]["provenance"] == "field"
    assert d["status"] == "pending" and d["id"].startswith("rajkot-")


def test_provisional_nodes_carry_wide_intervals(world):
    store, _, _ = world
    ev = store.dispatches()[0]["evidence"]
    assert ev["trigger_sigma"] >= 3.0
    assert ev["evidence"]["calibration"] == "provisional"


def test_a_second_cycle_is_idempotent(world):
    store, runner, first = world
    before = {d["id"] for d in store.dispatches()}
    again = runner.run_cycle(NOW)
    assert again["new_dispatches"] == 0
    assert {d["id"] for d in store.dispatches()} == before
    assert again["suppressed_new"] == 0          # only hours past the mark count


def test_the_cycle_is_recorded(world):
    store, _, _ = world
    last = store.last_cycle()
    assert last["nodes_reporting"] == 5 and last["duration_s"] >= 0


def test_no_nodes_is_a_warning_not_a_crash(tmp_path):
    runner = FieldRunner(Store(":memory:"),
                         FieldConfig(state_dir=tmp_path,
                                     background_days=SNAPSHOT_DAYS))
    out = runner.run_cycle(NOW)
    assert out["warnings"] and out["nodes"] == {}


def test_an_unavailable_background_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("SETU_CACHE_DIR", str(tmp_path / "empty"))
    runner = FieldRunner(Store(":memory:"),
                         FieldConfig(state_dir=tmp_path, background_days=SNAPSHOT_DAYS),
                         cache=HttpCache(tmp_path / "empty"))
    out = runner.run_cycle(NOW)
    assert out["background"]["available"] is False
    assert any("no background" in w for w in out["warnings"])
