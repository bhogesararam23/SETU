"""The whole field path, through the public interfaces only.

A simulated fleet posts frames over HTTP with per-node tokens, a cycle turns
them into dispatches, and an officer reads and signs them off. Nothing here
reaches into the store to arrange a result.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from setu.api import server
from setu.api.field import FieldServices
from setu.config import load_site
from setu.field import simulate
from setu.field.auth import DeviceAuth, OperatorAuth
from setu.field.cycle import FieldConfig, FieldRunner
from setu.field.store import Store
from setu.io import openmeteo as om
from setu.io.cache import HttpCache

TestClient = pytest.importorskip("fastapi.testclient").TestClient
SNAPSHOT = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"
DAYS = 92
NOW = datetime(2026, 10, 10, 18, 40, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
    monkeypatch.setenv("SETU_OFFLINE", "1")


@pytest.fixture(scope="module")
def deployment(tmp_path_factory):
    state = tmp_path_factory.mktemp("deploy")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAPSHOT))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        bg, _ = om.load_hourly(site, HttpCache(), past_days=DAYS, forecast_days=0)
        devices = DeviceAuth("e2e-secret-" + "x" * 24)
        ops = OperatorAuth(state / "ops.json")
        tokens = {"officer": ops.create("officer", "dispatcher"),
                  "auditor": ops.create("auditor", "viewer")}
        store = Store(state / "setu.db")
        runner = FieldRunner(store, FieldConfig(
            state_dir=state, background_days=DAYS, threshold=15.0))
        client = TestClient(server.build_app(
            "rajkot", field=FieldServices(store, ops, devices, runner)))

        # The fleet, posting in batches of 50 the way a recovering node would.
        by_node: dict[str, list[dict]] = {}
        for doc in simulate.frames_for(bg, site, node_count=4, hours=60,
                                       end=bg.index[-1]):
            by_node.setdefault(doc["node"], []).append(doc)
        # The server clock for validation is real time, which is long after the
        # simulated window; frames older than a week are refused, as they should
        # be for a node whose clock never synced. Replay inside the window by
        # pinning the validator's clock.
        import setu.api.field as api_field
        real = api_field.parse_frame
        mp.setattr(api_field, "parse_frame", lambda d: real(d, NOW))
        posted = {"accepted": 0, "rejected": 0}
        for node, docs in by_node.items():
            for i in range(0, len(docs), 50):
                r = client.post("/api/v1/ingest", content=json.dumps({"frames": docs[i:i + 50]}),
                                headers={"X-Device-Token": devices.token_for(node)})
                assert r.status_code == 200, r.text
                posted["accepted"] += r.json()["accepted"]
                posted["rejected"] += len(r.json()["rejected"])
        summary = runner.run_cycle(NOW)
    return client, tokens, posted, summary, by_node


def auth(t):
    return {"Authorization": f"Bearer {t}"}


def test_every_frame_the_fleet_sent_was_accepted(deployment):
    _, _, posted, _, by_node = deployment
    assert posted["rejected"] == 0
    assert posted["accepted"] == sum(len(v) for v in by_node.values())


def test_the_fleet_view_matches_what_was_sent(deployment):
    client, tokens, _, _, by_node = deployment
    fleet = client.get("/api/v1/fleet", headers=auth(tokens["auditor"])).json()
    assert {n["node"] for n in fleet["nodes"]} == set(by_node)
    assert all(n["missing_24h"] == 0 for n in fleet["nodes"])


def test_the_cycle_produced_dispatches_an_officer_can_read(deployment):
    client, tokens, _, summary, _ = deployment
    assert summary["new_dispatches"] > 0
    out = client.get("/api/v1/dispatches?status=pending",
                     headers=auth(tokens["auditor"])).json()
    assert out["count"] == summary["new_dispatches"]
    top = out["dispatches"][0]
    assert top["status"] == "pending" and top["evidence"]["requires_signoff"] is True
    assert [d["priority"] for d in out["dispatches"]] == sorted(
        (d["priority"] for d in out["dispatches"]), reverse=True)


def test_a_viewer_cannot_sign_off_but_a_dispatcher_can(deployment):
    client, tokens, _, _, _ = deployment
    top = client.get("/api/v1/dispatches?status=pending",
                     headers=auth(tokens["officer"])).json()["dispatches"][0]["id"]
    url = f"/api/v1/dispatches/{top}/signoff"
    assert client.post(url, json={"decision": "approved"},
                       headers=auth(tokens["auditor"])).status_code == 403
    done = client.post(url, json={"decision": "approved", "note": "crew 4"},
                       headers=auth(tokens["officer"]))
    assert done.status_code == 200 and done.json()["status"] == "approved"
    after = client.get(f"/api/v1/dispatches/{top}", headers=auth(tokens["auditor"])).json()
    assert after["signoffs"][0]["actor"] == "officer"


def test_unauthenticated_callers_see_nothing(deployment):
    client, *_ = deployment
    assert client.get("/api/v1/dispatches").status_code == 401
    assert client.get("/api/v1/fleet").status_code == 401
    assert client.get("/readyz").json()["ok"] is True
