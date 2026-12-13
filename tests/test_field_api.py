import json
from datetime import datetime, timedelta, timezone

import pytest

from setu.api import server
from setu.api.field import MAX_BATCH, FieldServices
from setu.field.auth import DeviceAuth, OperatorAuth
from setu.field.store import Store

TestClient = pytest.importorskip("fastapi.testclient").TestClient
SECRET = "s" * 32
DEVICES = DeviceAuth(SECRET)


def doc(node="rajkot-03", seq=1, minutes_ago=3, **over):
    ts = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
          ).strftime("%Y-%m-%dT%H:%M:%SZ")
    d = {"schema": "setu.node.v1", "node": node, "seq": seq, "ts": ts,
         "health": 15, "raw": {"pm1": 8, "pm25": 14, "pm4": 20, "pm10": 31},
         "met": {"rh": 60, "temp_c": 30}}
    d.update(over)
    return d


def post(client, body, node="rajkot-03", token=None):
    token = DEVICES.token_for(node) if token is None else token
    return client.post("/api/v1/ingest", content=json.dumps(body),
                       headers={"X-Device-Token": token})


ACTION = {"id": "rajkot-03-sweep-20261010T1100Z", "node": "rajkot-03",
          "source": "road_dust", "lever": "sweep", "owner": "roads",
          "priority": 2.5, "dispatched_at": "2026-10-10T11:00:00Z",
          "recheck_at": None}


@pytest.fixture
def open_client():
    svc = FieldServices(Store(":memory:"), OperatorAuth(None), DEVICES)
    return TestClient(server.build_app("rajkot", field=svc)), svc


@pytest.fixture
def secured(tmp_path):
    ops = OperatorAuth(tmp_path / "ops.json")
    tokens = {r: ops.create(r, r) for r in ("viewer", "dispatcher", "admin")}
    svc = FieldServices(Store(":memory:"), ops, DEVICES)
    svc.store.add_dispatch(ACTION)
    return TestClient(server.build_app("rajkot", field=svc)), svc, tokens


def auth(token):
    return {"Authorization": f"Bearer {token}"}


# ------------------------------------------------------------------- ingest
def test_ingest_stores_a_frame_and_a_retry_is_a_duplicate(open_client):
    client, svc = open_client
    r = post(client, doc())
    assert r.status_code == 200 and r.json()["accepted"] == 1
    again = post(client, doc()).json()
    assert again["accepted"] == 0 and again["duplicates"] == 1
    assert svc.store.nodes() == ["rajkot-03"]


def test_a_batch_reports_each_frame_it_refused(open_client):
    client, _ = open_client
    batch = {"frames": [doc(seq=1), doc(seq=2, raw={"pm25": -5}),
                        doc(seq=3, node="rajkot-09")]}
    out = post(client, batch).json()
    assert out["accepted"] == 1
    codes = {r["index"]: r["code"] for r in out["rejected"]}
    assert codes == {1: "out_of_range", 2: "forbidden_node"}


def test_wrong_or_missing_device_token_is_401_and_stores_nothing(open_client):
    client, svc = open_client
    assert post(client, doc(), token="nope").status_code == 401
    assert client.post("/api/v1/ingest", json=doc()).status_code == 401
    # a valid token for a different node must not work either
    assert post(client, doc(), token=DEVICES.token_for("rajkot-04")).status_code == 401
    assert svc.store.nodes() == []


def test_bad_bodies_are_400_and_oversize_batches_refused(open_client):
    client, _ = open_client
    h = {"X-Device-Token": DEVICES.token_for("rajkot-03")}
    assert client.post("/api/v1/ingest", content=b"{oops", headers=h).status_code == 400
    big = {"frames": [doc(seq=i) for i in range(MAX_BATCH + 1)]}
    assert post(client, big).status_code == 400
    assert client.post("/api/v1/ingest", content=b" " * (300 * 1024),
                       headers=h).status_code == 413


def test_ingest_is_disabled_without_a_device_secret():
    svc = FieldServices(Store(":memory:"), OperatorAuth(None), None)
    client = TestClient(server.build_app("rajkot", field=svc))
    assert client.post("/api/v1/ingest", json=doc()).status_code == 503


# ------------------------------------------------------------------- reads
def test_fleet_shows_nodes_online(open_client):
    client, _ = open_client
    post(client, doc())
    fleet = client.get("/api/v1/fleet").json()
    assert fleet["total"] == 1 and fleet["online"] == 1


def test_open_mode_signs_off_as_local_console(open_client):
    client, svc = open_client
    svc.store.add_dispatch(ACTION)
    r = client.post(f"/api/v1/dispatches/{ACTION['id']}/signoff",
                    json={"decision": "approved", "note": "crew 2"})
    assert r.status_code == 200
    assert r.json()["signoffs"][0]["actor"] == "local-console"


# --------------------------------------------------------------------- auth
def test_every_operator_route_needs_a_token_when_auth_is_configured(secured):
    client, _, _ = secured
    for path in ("/api/v1/fleet", "/api/v1/dispatches", "/api/v1/cycle",
                 "/api/v1/audit", "/api/site", "/api/queue", "/api/health"):
        r = client.get(path)
        assert r.status_code == 401, path
        assert r.json()["code"] == "unauthorized"


def test_the_page_and_the_probes_stay_open(secured):
    client, _, _ = secured
    for path in ("/", "/healthz", "/readyz", "/openapi.json"):
        assert client.get(path).status_code == 200, path


def test_roles_gate_signoff_and_audit(secured):
    client, _, t = secured
    url = f"/api/v1/dispatches/{ACTION['id']}/signoff"
    body = {"decision": "approved"}
    assert client.get("/api/v1/dispatches", headers=auth(t["viewer"])).status_code == 200
    assert client.post(url, json=body, headers=auth(t["viewer"])).status_code == 403
    assert client.get("/api/v1/audit", headers=auth(t["dispatcher"])).status_code == 403
    r = client.post(url, json=body, headers=auth(t["dispatcher"]))
    assert r.status_code == 200 and r.json()["signoffs"][0]["actor"] == "dispatcher"
    events = client.get("/api/v1/audit", headers=auth(t["admin"])).json()["events"]
    assert events[0]["event"] == "dispatch_approved"
    assert events[0]["actor"] == "dispatcher"


def test_illegal_and_unknown_signoffs_have_distinct_errors(secured):
    client, _, t = secured
    h = auth(t["dispatcher"])
    url = f"/api/v1/dispatches/{ACTION['id']}/signoff"
    r = client.post(url, json={"decision": "completed"}, headers=h)
    assert r.status_code == 409 and r.json()["code"] == "illegal_transition"
    r = client.post("/api/v1/dispatches/zzz/signoff", json={"decision": "approved"}, headers=h)
    assert r.status_code == 404
    assert client.post(url, json={"decision": "obliterate"}, headers=h).status_code == 422


def test_a_wrong_token_is_rejected_and_me_reports_the_role(secured):
    client, _, t = secured
    assert client.get("/api/v1/me", headers=auth("wrong")).status_code == 401
    assert client.get("/api/v1/me", headers=auth(t["admin"])).json()["role"] == "admin"


def test_readyz_reports_the_store(open_client):
    client, svc = open_client
    body = client.get("/readyz").json()
    assert body["ok"] and body["checks"]["store"] and not body["checks"]["cycle_recorded"]
    svc.store.record_cycle({"nodes_reporting": 0})
    assert client.get("/readyz").json()["checks"]["cycle_recorded"]


def test_the_console_ships_a_field_tab_that_sends_the_session_token():
    from pathlib import Path
    root = Path(server.__file__).resolve().parents[3] / "dashboard"
    html = (root / "index.html").read_text()
    assert 'id="panel-field"' in html and "/static/field.js" in html
    assert "sessionStorage" in (root / "app.js").read_text()
    js = (root / "field.js").read_text()
    # Server-supplied strings are placed as text. Nothing here may build markup.
    assert "innerHTML" not in js
    assert "/api/v1/dispatches/" in js and "signoff" in js


def test_the_csp_still_forbids_inline_script_on_the_console_page(open_client):
    client, _ = open_client
    csp = client.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("style-src")[0]


def test_readyz_reports_the_notification_queue(open_client):
    client, _ = open_client
    assert client.get("/readyz").json()["outbox"] == {"delivered": 0, "pending": 0,
                                                       "abandoned": 0}
