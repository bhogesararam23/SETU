from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from setu.errors import ConfigError
from setu.field.notify import (SIGNATURE_HEADER, deliver_due, sign,
                               validate_url, verify_signature)
from setu.field.store import Store

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
ACTION = {"id": "a-1", "node": "rajkot-03", "source": "road_dust",
          "lever": "sweep", "owner": "roads", "priority": 2.5,
          "dispatched_at": "2026-10-10T11:00:00Z", "recheck_at": None,
          "evidence": {"posterior": {"road_dust": 0.8}, "calibration": "provisional"}}


class Recorder:
    def __init__(self, *codes):
        self.codes, self.calls = list(codes), []

    def __call__(self, url, **kw):
        self.calls.append((url, kw))
        code = self.codes.pop(0) if self.codes else 200
        if code == "raise":
            raise ConnectionError("down")
        return SimpleNamespace(status_code=code)


@pytest.fixture
def store():
    s = Store(":memory:")
    s.add_dispatch(ACTION, notify=True)
    return s


def test_a_dispatch_without_notify_queues_nothing():
    s = Store(":memory:")
    s.add_dispatch(ACTION)
    assert s.due_outbox(NOW) == []


def test_delivery_is_signed_and_marks_the_row(store):
    post = Recorder(200)
    assert deliver_due(store, "https://x.example/hook", "k", post=post, now=NOW) \
        == {"sent": 1, "failed": 0}
    _, kw = post.calls[0]
    assert verify_signature("k", kw["data"].decode(), kw["headers"][SIGNATURE_HEADER])
    assert not verify_signature("other", kw["data"].decode(), kw["headers"][SIGNATURE_HEADER])
    assert store.outbox_stats() == {"delivered": 1, "pending": 0, "abandoned": 0}
    assert deliver_due(store, "https://x.example/hook", "k", post=post, now=NOW)["sent"] == 0


def test_failures_back_off_and_eventually_abandon(store):
    post = Recorder(*(500 for _ in range(20)))
    when = NOW
    for attempt in range(8):
        out = deliver_due(store, "https://x.example/h", "k", post=post, now=when)
        assert out["failed"] == 1
        # not due again until its backoff has passed
        assert deliver_due(store, "https://x.example/h", "k", post=post,
                           now=when + timedelta(seconds=30))["failed"] == 0 or attempt == 0
        when += timedelta(hours=7)
    assert store.outbox_stats()["abandoned"] == 1
    assert deliver_due(store, "https://x.example/h", "k", post=post, now=when) \
        == {"sent": 0, "failed": 0}


def test_a_network_error_is_a_retry_not_a_crash(store):
    out = deliver_due(store, "https://x.example/h", "k", post=Recorder("raise"), now=NOW)
    assert out == {"sent": 0, "failed": 1}
    assert store.outbox_stats()["pending"] == 1


def test_the_body_is_compact_and_carries_the_decision_inputs(store):
    post = Recorder(200)
    deliver_due(store, "https://x.example/h", "k", post=post, now=NOW)
    import json
    body = json.loads(post.calls[0][1]["data"])
    assert body["event"] == "dispatch.created"
    assert body["dispatch"]["id"] == "a-1" and body["posterior"] == {"road_dust": 0.8}


@pytest.mark.parametrize("url", ["https://ops.example.gov.in/hook",
                                 "http://127.0.0.1:9000/h", "http://localhost/h"])
def test_acceptable_webhook_urls(url):
    assert validate_url(url) == url


@pytest.mark.parametrize("url", ["http://ops.example.gov.in/hook", "ftp://x/y",
                                 "https://169.254.169.254/latest", "notaurl",
                                 "https://0.0.0.0/h"])
def test_unacceptable_webhook_urls(url):
    with pytest.raises(ConfigError):
        validate_url(url)


def test_signature_is_stable():
    assert sign("k", "body") == sign("k", "body") != sign("k2", "body")
