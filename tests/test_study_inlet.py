from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu import grid
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import inlet

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:8]
        return inlet.run(hourly, site, nodes, folds=3)


def test_every_registered_setting_is_present(out):
    assert list(out["settings"]) == ["6", "4", "2.5"]
    for s in out["settings"].values():
        assert {"coarse_retention", "boosted_mae_change", "classifier", "coarse_recall",
                "ablation"} <= set(s)


def test_a_tighter_inlet_keeps_less_of_the_coarse_reading(out):
    r = [out["settings"][k]["coarse_retention"]["R"] for k in ("6", "4", "2.5")]
    assert r == sorted(r, reverse=True) and r[-1] < 1.0


def test_the_lossless_reference_is_not_among_the_lossy_settings(out):
    assert "none" not in out["settings"] and out["lossless"]["coarse_recall"] > 0


def test_tests_report_their_floor(out):
    for s in out["settings"].values():
        for t in (s["classifier"]["test"], s["ablation"]["test"]):
            assert t["p"] is None or t["p"] >= t["floor"] > 0


def test_the_assumption_travels_with_the_result(out):
    assert "assumptions" in out["note"] and out["k"] == 3.0
