from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import arrival_model

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        return arrival_model.run(hourly, site, nodes=5)


def test_every_registered_scenario_is_run(out):
    from setu.study import arrival_model as am
    assert [r["skew_minutes"] for r in out["skew"]] == list(am.SKEWS)
    assert len(out["duplicate_reorder"]) == len(am.VICTIMS)
    assert len(out["original_parameters"]) == 4 * len(am.VICTIMS)


def test_every_hypothesis_has_a_verdict_and_its_inputs(out):
    assert set(out["hypotheses"]) == {
        "H1_lag_signal_names_stored_skews", "H2_far_ahead_node_vanishes",
        "H3_quantile_separates_reordering", "H4_no_regression_no_false_positive"}
    for r in out["skew"]:
        assert 0.0 <= r["stored_fraction"] <= 1.0 and r["stored"] + r["rejected_at_ingest"] <= r["sent"]


def test_the_assumptions_travel_with_the_result(out):
    assert "assumption" in out["note"] and "share an author" in out["note"]
    assert "live" in out["fleet"]["clock"]
