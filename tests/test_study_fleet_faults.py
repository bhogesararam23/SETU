from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import fleet_faults

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        return fleet_faults.run(hourly, site, nodes=5, hours=72, victims=(0,))


def test_every_fault_is_run_against_the_clean_fleet(out):
    from setu.field import simulate
    assert {s["fault"] for s in out["scenarios"]} == set(simulate.GENERATOR_FAULTS)
    assert out["fleet"]["clean_dispatches"] > 0


def test_each_scenario_reports_the_comparison_it_was_registered_for(out):
    for s in out["scenarios"]:
        assert {"D", "disturbed_nodes", "ingest", "findings", "added", "removed"} <= set(s)
        assert s["ingest"]["stored"] <= s["ingest"]["sent"]


def test_duplicates_are_stored_once_and_nothing_else_is_lost(out):
    for s in out["scenarios"]:
        assert s["ingest"]["stored"] == s["ingest"]["distinct_sent"]
    dup = next(s for s in out["scenarios"] if s["fault"] == "duplicate_reorder")
    assert dup["ingest"]["sent"] > dup["ingest"]["distinct_sent"]


def test_the_outage_scenario_runs_a_cycle_before_and_after_the_burst(out):
    s = next(s for s in out["scenarios"] if s["fault"] == "outage_flood")
    assert "outage" in s and s["outage"]["window"][0] < s["outage"]["window"][1]


def test_every_hypothesis_has_a_stated_verdict(out):
    assert set(out["hypotheses"]) == {
        "H1_isolation", "H2_intact_readings_within_10pct", "H3_stuck_vane_changes_nothing",
        "H4_late_burst_backfills_unmarked", "H5_no_frame_lost", "H6_detector"}
    assert "regression guard" in out["note"]


def test_late_markers_are_found_in_nested_structures():
    from setu.study.fleet_faults import _has_late_marker
    assert _has_late_marker({"evidence": {"was_late": True}})
    assert not _has_late_marker({"evidence": {"posterior": {"road_dust": 0.8}}})
