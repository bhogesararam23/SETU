from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import detector_robustness

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        return detector_robustness.run(hourly, site, nodes=5)


def test_all_registered_scenarios_are_run(out):
    from setu.study import detector_robustness as dr
    assert len(out["variants"]) == len(dr.VARIANTS) == 12
    assert len(out["original_parameters"]) == 5 * len(dr.VICTIMS)
    assert set(out["hypotheses"]) == {"H1_reordered_delivery_unnamed",
                                      "H2_original_faults_no_regression", "H3_untuned_variants"}


def test_every_variant_records_what_was_named_and_where(out):
    for v in out["variants"] + out["original_parameters"]:
        assert {"fault", "victim", "named", "elsewhere", "correct"} <= set(v)


def test_the_study_states_that_it_is_a_regression_result(out):
    assert "regression" in out["note"] and "share an author" in out["note"]


def test_the_quantile_in_use_is_recorded(out):
    from setu.field import faults
    assert out["fleet"]["lag_quantile"] == faults.LAG_QUANTILE
