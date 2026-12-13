from datetime import datetime, timedelta, timezone

import pytest

from setu.field.schema import parse_frame
from setu.field.store import IllegalTransition, Store, UnknownDispatch

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)


def frame(seq, minutes_ago=2, node="rajkot-07", **over):
    ts = (NOW - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = {"schema": "setu.node.v1", "node": node, "seq": seq, "ts": ts,
           "health": 0b1111,
           "raw": {"pm1": 8, "pm25": 14, "pm4": 20, "pm10": 31},
           "met": {"rh": 60, "temp_c": 30}}
    doc.update(over)
    return parse_frame(doc, NOW)


ACTION = {"id": "a-1", "node": "rajkot-07", "source": "road_dust",
          "lever": "sweep", "owner": "roads", "priority": 3.2,
          "dispatched_at": "2026-10-10 11:00:00", "recheck_at": "2026-10-10 13:30:00"}


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_a_retried_frame_is_stored_once(store):
    assert store.add_frame(frame(1)) is True
    assert store.add_frame(frame(1)) is False
    assert len(store.readings("rajkot-07", NOW - timedelta(hours=1))) == 1


def test_readings_come_back_utc_indexed_and_windowed(store):
    for i, m in enumerate((90, 60, 30, 2)):
        store.add_frame(frame(i, minutes_ago=m))
    df = store.readings("rajkot-07", NOW - timedelta(minutes=70))
    assert list(df["seq"]) == [1, 2, 3]
    assert str(df.index.tz) == "UTC"
    assert store.readings("nobody", NOW - timedelta(days=1)).empty


def test_node_status_reports_online_and_dropouts(store):
    for seq in (1, 2, 5):                     # 3 and 4 never arrived
        store.add_frame(frame(seq, minutes_ago=10 - seq))
    store.add_frame(frame(1, node="old", minutes_ago=300))
    status = {s["node"]: s for s in store.node_status(NOW)}
    assert status["rajkot-07"]["online"] and status["rajkot-07"]["missing_24h"] == 2
    assert not status["old"]["online"]


def test_dispatch_lifecycle_and_audit(store):
    assert store.add_dispatch(ACTION) is True
    assert store.add_dispatch(ACTION) is False
    d = store.sign_off("a-1", "officer.a", "approved", "crew 3")
    assert d["status"] == "approved" and d["signoffs"][0]["actor"] == "officer.a"
    store.sign_off("a-1", "officer.a", "completed")
    events = [e["event"] for e in store.audit_log()]
    assert events[:2] == ["dispatch_completed", "dispatch_approved"]


def test_illegal_transitions_and_unknown_ids_are_refused(store):
    store.add_dispatch(ACTION)
    with pytest.raises(IllegalTransition):
        store.sign_off("a-1", "x", "completed")       # never approved
    store.sign_off("a-1", "x", "rejected")
    with pytest.raises(IllegalTransition):
        store.sign_off("a-1", "x", "approved")        # rejection is final
    with pytest.raises(UnknownDispatch):
        store.sign_off("nope", "x", "approved")


def test_dispatches_list_by_priority_and_status(store):
    store.add_dispatch(ACTION)
    store.add_dispatch({**ACTION, "id": "a-2", "priority": 9.0})
    assert [d["id"] for d in store.dispatches("pending")] == ["a-2", "a-1"]
    store.sign_off("a-2", "x", "rejected")
    assert [d["id"] for d in store.dispatches("pending")] == ["a-1"]


def test_database_survives_reopen(tmp_path):
    path = tmp_path / "s.db"
    s = Store(path)
    s.add_frame(frame(1))
    s.close()
    again = Store(path)
    assert again.nodes() == ["rajkot-07"] and again.integrity() == "ok"
    again.close()


def test_a_database_from_a_newer_service_is_refused(tmp_path):
    from setu.field.store import SCHEMA_VERSION, StoreError
    path = tmp_path / "future.db"
    s = Store(path)
    s._db.execute("UPDATE meta SET value=? WHERE key='schema_version'",
                  (str(SCHEMA_VERSION + 1),))
    s.close()
    with pytest.raises(StoreError, match="Upgrade the service"):
        Store(path)
