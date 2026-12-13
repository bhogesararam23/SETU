import dataclasses
from pathlib import Path

import pytest

from setu.config import load_action_table
from setu.study import sensitivity as sens

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


def test_gate_and_half_life_edits_do_not_touch_the_original_table():
    t = load_action_table()
    g = sens.with_gates(t, min_source_posterior=0.9)
    h = sens.with_half_life_scale(t, 2.0)
    assert g.gates.min_source_posterior == 0.9 and t.gates.min_source_posterior != 0.9
    base = next(v for v in t.levers.values() if v.half_life_min)
    assert h.levers[base.key].half_life_min == pytest.approx(2.0 * base.half_life_min)
    assert t.levers[base.key].half_life_min == base.half_life_min
    unmeasured = [k for k, v in t.levers.items() if v.half_life_min is None]
    assert all(h.levers[k].half_life_min is None for k in unmeasured)


def test_the_shipped_values_are_on_every_axis():
    t = load_action_table()
    assert t.gates.min_source_posterior in sens.POSTERIOR_FLOORS
    assert (t.gates.persistence_windows, t.gates.persistence_of) in sens.PERSISTENCE
    assert t.gates.min_dwell_minutes in sens.DWELL_MINUTES
    assert 1.0 in sens.HALF_LIFE_SCALES and 15.0 in sens.ACTION_LEVELS


@pytest.fixture(scope="module")
def study():
    import os
    from setu import pipeline, grid, twin
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:5]
        t = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
        products, _, _ = pipeline.calibrate_all(t, nodes, 15.0)
        table = load_action_table()
        pipeline.attribute_all(products, nodes, table.gates.min_source_posterior)
        return sens.run(products, 15.0, float(site.coarse_action_ugm3))


def test_a_higher_action_level_never_produces_more_dispatches(study):
    counts = [r["dispatches"] for r in study["axes"]["action_level_ugm3"]]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[-1]


def test_a_stricter_posterior_floor_never_produces_more_dispatches(study):
    counts = [r["dispatches"] for r in study["axes"]["min_source_posterior"]]
    assert counts == sorted(counts, reverse=True)


def test_dropping_the_uncertainty_gate_can_only_add_dispatches(study):
    on, off = study["axes"]["interval_excludes_threshold"]
    assert on["value"] is True and off["dispatches"] >= on["dispatches"]


def test_exactly_one_value_per_axis_is_marked_shipped(study):
    for name, rows in study["axes"].items():
        assert sum(1 for r in rows if r["shipped"]) == 1, name


def test_the_joint_grid_covers_every_pair(study):
    assert len(study["grid_level_by_floor"]) == len(sens.ACTION_LEVELS) * len(sens.POSTERIOR_FLOORS)


def test_findings_are_stated_in_words(study):
    assert study["findings"] and all(isinstance(f, str) for f in study["findings"])
