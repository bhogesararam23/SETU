"""Peer-relative drift monitoring: common mode cancels, clean noise does not quarantine."""

import numpy as np
import pandas as pd

from setu.calibrate.drift import (PEER_MIN_ALARMS, PEER_MONITOR, CusumMonitor,
                                  monitor_series, peer_relative, quarantine_nodes)


def _index(n):
    return pd.date_range("2026-09-01", periods=n, freq="h")


def test_peer_relative_subtracts_the_cross_sectional_median():
    idx = _index(10)
    common = pd.Series(np.linspace(0, 5, 10), index=idx)
    a = common + 1.0
    b = common - 1.0
    out = peer_relative({"a": a, "b": b})
    # Median of {+1,-1} offsets is 0 relative to common, so relatives are ±1.
    assert np.allclose(out["a"], 1.0)
    assert np.allclose(out["b"], -1.0)


def test_a_synthetic_clean_peer_residual_is_not_quarantined():
    rng = np.random.default_rng(0)
    idx = _index(1000)
    series = pd.Series(rng.normal(0.0, 2.0, 1000), index=idx)
    monitor, alarms = monitor_series(series, min_alarms=PEER_MIN_ALARMS, **PEER_MONITOR)
    assert len(alarms) < PEER_MIN_ALARMS
    assert quarantine_nodes({"clean": (monitor, 0)}, max_alarms=PEER_MIN_ALARMS) == []


def test_a_peer_relative_ramp_still_trips_the_monitor():
    idx = _index(1200)
    # Fleet common mode plus one node that ramps away.
    common = pd.Series(np.linspace(0, 8, 1200), index=idx)
    clean = {f"n{i}": common + np.random.default_rng(i).normal(0, 0.5, 1200)
             for i in range(6)}
    drifting = common + np.linspace(0, 20, 1200)
    residuals = {**clean, "bad": drifting}
    relative = peer_relative(residuals)
    monitor, alarms = monitor_series(relative["bad"], min_alarms=1,
                                     allowance=0.5, interval=5.0, warm_up=168,
                                     cooldown=168)
    assert alarms, "a node that ramps away from the fleet median must alarm"


def test_pipeline_no_longer_quarantines_every_live_node(monkeypatch):
    from pathlib import Path
    from setu import pipeline
    snap = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"
    monkeypatch.setenv("SETU_CACHE_DIR", str(snap))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    result = pipeline.run(node_limit=40, threshold=15.0)
    n_q = len(result.summary.get("quarantined", []))
    n_nodes = result.summary.get("nodes") or 40
    assert n_q < n_nodes, (
        f"peer-relative monitor still quarantined every node ({n_q}/{n_nodes})")
    assert n_q >= 0
