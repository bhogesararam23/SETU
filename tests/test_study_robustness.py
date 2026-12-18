from types import SimpleNamespace

import pytest

from setu.study import robustness as rb


def fake_result(shift):
    return SimpleNamespace(
        calibration=[{"before": {"mae": 10.0 + shift}, "after": {"mae": 3.0 + shift, "r2": 0.6},
                      "interval_coverage": 0.79}, {"before": {"mae": 12.0}, "after": {"mae": 4.0, "r2": 0.5},
                                                   "interval_coverage": 0.81}],
        transfer={"mean_mae_after": 3.4 + shift},
        attribution={"accuracy": 0.6 + shift / 10, "accuracy_above_060": 0.84, "abstained": 0.5},
        response={"actions": 100 + int(shift * 10), "suppressed": 1000},
        summary={"quarantined": ["a"]},
        forecast=[{"horizon_h": 1, "skill_vs_persistence": 0.03 + shift / 10},
                  {"horizon_h": 3, "skill_vs_persistence": -0.02}])


def test_headline_averages_per_node_rows_and_names_each_horizon():
    h = rb.headline(fake_result(0.0))
    assert h["calibration_mae_after"] == pytest.approx(3.5)
    assert h["forecast_skill_1h"] == pytest.approx(0.03) and "forecast_skill_3h" in h
    assert h["nodes_quarantined"] == 1.0


def test_replicates_are_run_once_per_seed_and_summarised():
    seen = []

    def fake(site, **kw):
        seen.append(kw["twin_seed"])
        return fake_result(kw["twin_seed"] % 3)

    out = rb.run([1, 2, 3, 4], nodes=4, pipeline_run=fake)
    assert seen == [1, 2, 3, 4]
    m = out["metrics"]["attribution_accuracy"]
    assert m["n"] == 4 and m["min"] <= m["mean"] <= m["max"]
    assert m["ci_low"] <= m["mean"] <= m["ci_high"]
    assert out["forecast_skill_positive_in_every_seed"]["forecast_skill_3h"] is False


def test_one_seed_is_refused_because_it_has_no_spread():
    with pytest.raises(ValueError):
        rb.run([7], pipeline_run=lambda *a, **k: None)


def test_the_twin_seed_actually_changes_the_pipeline(monkeypatch):
    from pathlib import Path

    from setu import pipeline
    snap = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"
    monkeypatch.setenv("SETU_CACHE_DIR", str(snap))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    a = rb.headline(pipeline.run(node_limit=6, threshold=15.0, twin_seed=1))
    b = rb.headline(pipeline.run(node_limit=6, threshold=15.0, twin_seed=2))
    assert a["calibration_mae_after"] != b["calibration_mae_after"]
