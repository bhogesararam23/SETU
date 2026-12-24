"""Reconciling dispatches across cycles (X018), at the unit level."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from setu.field.cycle import FieldConfig, FieldRunner
from setu.field.store import Store, UnknownDispatch
from setu.respond import Observation
from setu.respond.engine import Action

NOW = datetime(2026, 10, 10, 18, 40, tzinfo=UTC)


def action(node="rajkot-01", lever="signal_retiming", at="2026-10-10 18:30"):
    ts = pd.Timestamp(at)
    return Action(id="A00001", node=node, source="traffic_combustion", lever=lever,
                  owner="traffic", dispatched_at=ts, recheck_at=None, trigger_value=30.0,
                  trigger_sigma=4.0, threshold=15.0, evidence={"posterior": {}},
                  requires_signoff=True, priority=1.0)


def obs(node="rajkot-01", at="2026-10-10 18:30"):
    return Observation(node=node, at=pd.Timestamp(at), value=30.0, sigma=4.0,
                       posterior={"traffic_combustion": 0.9}, threshold=15.0, low=22.0, high=38.0)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setenv("SETU_OFFLINE", "1")
    return FieldRunner(Store(":memory:"), FieldConfig(state_dir=tmp_path, notify=True))


def persist(runner, at, now=NOW, node="rajkot-01", cycle=True):
    if cycle:
        runner._created = set()
    ts = pd.Timestamp(at, tz="UTC")
    return runner._persist(action(node, at=at), obs(node, at), state_of={}, at_utc=ts, now=now)


def test_a_dispatch_older_than_the_threshold_is_flagged_late_and_not_notified(runner):
    persist(runner, "2026-10-10 05:30")                     # 13 h before NOW
    d = runner.store.dispatches()[0]
    assert d["evidence"]["evidence"]["late"]["age_hours"] > 6.0
    assert runner.store.due_outbox(NOW + timedelta(days=1)) == []


def test_a_timely_dispatch_carries_no_flag_and_is_notified(runner):
    persist(runner, "2026-10-10 18:30")
    d = runner.store.dispatches()[0]
    assert "late" not in d["evidence"]["evidence"]
    assert len(runner.store.due_outbox(NOW + timedelta(days=1))) == 1


def test_a_stale_pending_dispatch_from_an_earlier_cycle_is_superseded_not_deleted(runner):
    persist(runner, "2026-10-10 19:30")                     # cycle 1: wrong hour
    persist(runner, "2026-10-10 18:30")                     # cycle 2: corrected, inside the dwell
    rows = {d["id"]: d for d in runner.store.dispatches(limit=50)}
    old, new = "rajkot-01-signal_retiming-20261010T1930Z", "rajkot-01-signal_retiming-20261010T1830Z"
    assert rows[old]["status"] == "superseded" and rows[new]["status"] == "pending"
    assert rows[old]["evidence"]["superseded_by"] == new
    events = [e for e in runner.store.audit_log() if e["event"] == "dispatch_superseded"]
    assert len(events) == 1 and events[0]["detail"]["id"] == old and events[0]["detail"]["by"] == new
    assert runner._superseded == 1


def test_an_approved_dispatch_is_never_superseded_and_no_second_one_is_made(runner):
    persist(runner, "2026-10-10 19:30")
    old = "rajkot-01-signal_retiming-20261010T1930Z"
    runner.store.sign_off(old, "officer", "approved")
    assert persist(runner, "2026-10-10 18:30") == 0
    rows = {d["id"]: d for d in runner.store.dispatches(limit=50)}
    assert rows[old]["status"] == "approved" and len(rows) == 1


def test_two_dispatches_in_one_cycle_inside_the_dwell_are_not_reconciled_against_each_other(runner):
    persist(runner, "2026-10-10 18:30")
    assert persist(runner, "2026-10-10 19:00", cycle=False) == 0      # same cycle: first wins
    assert {d["status"] for d in runner.store.dispatches(limit=50)} == {"pending"}


def test_the_same_id_again_is_idempotent_and_supersedes_nothing(runner):
    persist(runner, "2026-10-10 18:30")
    assert persist(runner, "2026-10-10 18:30") == 0
    assert [d["status"] for d in runner.store.dispatches(limit=50)] == ["pending"]


def test_a_dispatch_outside_the_dwell_is_left_alone(runner):
    persist(runner, "2026-10-10 12:00")
    persist(runner, "2026-10-10 18:30")
    assert {d["status"] for d in runner.store.dispatches(limit=50)} == {"pending"}


def test_only_a_pending_dispatch_can_be_superseded(runner):
    persist(runner, "2026-10-10 18:30")
    old = runner.store.dispatches()[0]["id"]
    runner.store.sign_off(old, "officer", "rejected")
    assert runner.store.supersede(old, "x") is False
    with pytest.raises(UnknownDispatch):
        runner.store.supersede("nope", "x")


def test_a_superseded_dispatch_cannot_be_signed_off(runner):
    from setu.field.store import IllegalTransition
    persist(runner, "2026-10-10 19:30")
    persist(runner, "2026-10-10 18:30")
    old = "rajkot-01-signal_retiming-20261010T1930Z"
    with pytest.raises(IllegalTransition):
        runner.store.sign_off(old, "officer", "approved")
