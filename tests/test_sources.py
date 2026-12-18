"""Upstream probe reporting."""


import pytest

from setu.config import load_site
from setu.errors import UpstreamError
from setu.io import sources
from setu.io.cache import HttpCache


def test_offline_probe_does_not_claim_a_network_failure(monkeypatch):
    monkeypatch.setenv("SETU_OFFLINE", "1")
    report = sources.probe(load_site("rajkot"), HttpCache())
    assert report["probed"] is False
    assert report["sources"] == []
    assert "OFFLINE" in report["reason"]


def test_probe_records_reachable_sources(monkeypatch):
    monkeypatch.delenv("SETU_OFFLINE", raising=False)

    class Resp:
        status_code = 200
        text = '{"ok": true}'

    class Sess:
        def get(self, url, timeout=8.0):
            return Resp()

    cache = HttpCache()
    monkeypatch.setattr(type(cache), "session", property(lambda self: Sess()))
    monkeypatch.setattr(sources.cpcb, "reachability_report",
                        lambda *a, **k: {"probes": [], "consequence": "none"})
    report = sources.probe(load_site("rajkot"), cache)
    assert report["probed"] is True
    assert report["reachable"] is True
    assert all(s["reachable"] for s in report["sources"])

def test_require_raises_when_a_needed_source_is_down():
    report = {
        "probed": True,
        "sources": [{"name": "cpcb", "reachable": False, "note": "HTTP 503"}],
    }
    with pytest.raises(UpstreamError, match="503"):
        sources.require("cpcb", report)


def test_require_refuses_offline_reports():
    with pytest.raises(UpstreamError, match="offline"):
        sources.require("cpcb", {"probed": False, "sources": []})


def test_probe_as_dict_rounds_latency():
    p = sources.SourceProbe("x", "http://example", True, 200, 12.34, "ok")
    assert p.as_dict()["latency_ms"] == 12.3
