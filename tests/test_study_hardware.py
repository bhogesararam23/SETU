from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu import grid, twin
    from setu.config import load_site
    from setu.hardware.mie_twin import MieTwin
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import hardware

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:8]
        ideal = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
        mie = MieTwin(hourly, nodes, site, twin.TwinConfig(hygroscopic_b=0.0))
        return hardware.run(ideal, mie, nodes, folds=3)


def test_every_method_is_scored_on_both_twins(out):
    for key in ("calibration_ideal", "calibration_mie"):
        assert set(out[key]["methods"]) >= {"raw", "humidity", "linear", "boosted"}
    assert set(out["mae_ratio_mie_over_ideal"]) == {"raw", "humidity", "linear", "boosted"}


def test_the_transfer_test_names_its_unit_floor_and_family(out):
    t = out["classifier_transfer"]["test"]
    assert t["unit"] == "node" and t["p_floor"] > 0 and t["holm_family"] == 1
    assert out["classifier_transfer"]["accuracy_loss"] == pytest.approx(
        out["classifier_transfer"]["trained_on_mie_scored_on_mie"]["mean"]
        - out["classifier_transfer"]["trained_on_ideal_scored_on_mie"]["mean"], abs=0.02)


def test_the_optical_assumptions_travel_with_the_result(out):
    assert out["optics"]["calibrant"].startswith("PSL")
    assert "assumptions" in out["note"]
