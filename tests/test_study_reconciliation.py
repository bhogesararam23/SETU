from pathlib import Path

import pytest

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def out():
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import reconciliation

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        return reconciliation.run(hourly, site, victims=(0,))


def test_every_registered_hypothesis_has_a_verdict(out):
    assert set(out["hypotheses"]) == {
        "H1_healthy_nodes_match_clean", "H2_supersede_not_delete", "H3_late_flag_and_no_notice",
        "H4_single_cycle_unchanged", "H5_approved_survives"}


def test_superseded_dispatches_are_kept_linked_and_audited(out):
    for o in out["outage"]:
        assert len(o["superseded"]) == o["audit_events"] == o["summary_superseded"]
        assert o["superseded_have_link"] and not o["t1_ids_missing_afterwards"]


def test_late_checks_cover_every_dispatch_with_its_predicate(out):
    assert out["late_checks"]
    for c in out["late_checks"]:
        assert c["late_by_rule"] == (c["age_hours"] > out["fleet"]["late_after_hours"])


def test_without_a_committed_baseline_h4_is_not_claimed(out):
    assert out["hypotheses"]["H4_single_cycle_unchanged"]["holds"] is False


def test_the_untested_limit_travels_with_the_result(out):
    assert "flapping" in out["note"] and "share an author" in out["note"]
