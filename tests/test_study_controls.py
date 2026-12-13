from pathlib import Path

import pytest

from setu.study import controls, misspecification as ms

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def world():
    from setu import grid, twin
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:6]
        real = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
        null = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig(**controls.NULL_TWIN))
        return real, null, nodes, controls.run(real, null, nodes)


def test_the_null_twin_really_has_nothing_in_it(world):
    _, _, _, out = world
    assert out["null_twin_label_shares"] == {"regional_background": 1.0}


def test_a_permuted_label_model_is_not_the_real_model(world):
    _, _, _, out = world
    assert out["H1_permuted_labels"]["accuracy"]["mean"] < out["base_accuracy"]["mean"] - 0.3


def test_shuffling_inputs_destroys_accuracy(world):
    _, _, _, out = world
    assert out["H4_shuffled_inputs"]["within_bound"] is True
    assert out["tests"]["H4_unshuffled_minus_shuffled"]["observed"] > 0.3


def test_every_control_reports_its_bound_and_a_verdict_field(world):
    _, _, _, out = world
    assert out["H2_null_twin_named_share"]["bound"] == 0.20
    assert "within_bound" in out["H2_null_twin_named_share"]
    assert out["H3_null_twin_dispatches"]["total"] >= out["H3_null_twin_dispatches"]["coarse_source_dispatches"]
    assert out["tests"]["H1_permuted_minus_chance"]["family_size"] == 2


def test_the_grid_visits_base_once_and_each_other_value_once():
    s = ms.settings()
    assert s[0] == ("base", None)
    assert len(s) == 1 + sum(len(v) - 1 for v in ms.GRID.values())
    assert len(set(s)) == len(s)
    assert all(ms.DEFAULTS[n] != v for n, v in s[1:])


def test_a_twin_parameter_override_reaches_the_pipeline(monkeypatch):
    from setu import pipeline
    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAP))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    a = pipeline.run(node_limit=4, threshold=15.0, twin_overrides={"hygroscopic_b": 0.10})
    b = pipeline.run(node_limit=4, threshold=15.0, twin_overrides={"hygroscopic_b": 0.30})
    assert a.calibration[0]["before"]["mae"] != b.calibration[0]["before"]["mae"]


def test_study_run_orders_methods_and_computes_relative_change(monkeypatch):
    calls = []

    def fake(site, hourly, nodes, overrides, seed, **kw):
        calls.append((dict(overrides), seed))
        scale = 1.0 + (overrides.get("hygroscopic_b", 0.2) - 0.2)
        return {"mae_raw": 9 * scale, "mae_humidity": 4 * scale, "mae_linear": 2 * scale,
                "mae_boosted": 0.3, "attribution_accuracy": 0.84, "dispatches": 100.0}

    monkeypatch.setattr(ms, "one_run", fake)
    from setu.config import load_site
    from setu import grid
    out = ms.run(load_site("rajkot"), None, nodes=4, seeds=(1, 2), log=lambda m: None)
    assert out["ordering_holds_everywhere"] is True
    assert len(calls) == len(ms.settings()) * 2
    b03 = next(r for r in out["settings"] if r["parameter"] == "hygroscopic_b" and r["value"] == 0.30)
    assert b03["relative_to_base"]["mae_raw"] == pytest.approx(0.1, abs=1e-6)
    assert b03["relative_to_base"]["mae_boosted"] == pytest.approx(0.0)
