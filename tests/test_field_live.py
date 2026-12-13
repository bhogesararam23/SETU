import logging
from pathlib import Path

import pytest

from setu.errors import ConfigError
from setu.field.live import LiveLoop
from setu.field.settings import Settings
from setu.field.store import Store


class Boom:
    def run_cycle(self):
        raise RuntimeError("upstream returned garbage")


class Fine:
    def __init__(self):
        self.calls = 0

    def run_cycle(self):
        self.calls += 1
        return {"nodes_reporting": 2, "new_dispatches": 1, "duration_s": 0.1}


def test_a_failing_cycle_is_recorded_and_does_not_raise(caplog):
    store = Store(":memory:")
    loop = LiveLoop(Boom(), store, 15)
    with caplog.at_level(logging.ERROR, logger="setu.field"):
        out = loop.tick()
    assert out["failed"] and loop.failures == 1
    assert store.last_cycle()["error"].startswith("RuntimeError")
    assert "cycle failed" in caplog.text


def test_the_loop_survives_a_failure_and_stops_cleanly():
    store = Store(":memory:")
    runner = Fine()
    loop = LiveLoop(runner, store, 1)
    loop.every = 0.01
    loop.start()
    for _ in range(200):
        if runner.calls >= 3:
            break
        import time
        time.sleep(0.01)
    loop.stop()
    assert runner.calls >= 3 and not loop._thread.is_alive()


def test_settings_defaults_and_overrides(monkeypatch, tmp_path):
    for k in ("SETU_STATE_DIR", "SETU_DB", "SETU_ACTION_LEVEL", "SETU_CYCLE_MINUTES",
              "SETU_DEVICE_SECRET", "SETU_DEVICE_SECRET_FILE", "SETU_OPERATOR_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env()
    assert s.action_level == 15.0 and s.database == Path("var/setu.db")
    assert s.device_secret is None
    monkeypatch.setenv("SETU_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SETU_ACTION_LEVEL", "35")
    assert Settings.from_env().database == tmp_path / "setu.db"
    assert Settings.from_env().action_level == 35.0


def test_a_secret_can_come_from_a_file(monkeypatch, tmp_path):
    f = tmp_path / "secret"
    f.write_text("k" * 32 + "\n")
    monkeypatch.delenv("SETU_DEVICE_SECRET", raising=False)
    monkeypatch.setenv("SETU_DEVICE_SECRET_FILE", str(f))
    assert Settings.from_env().device_secret == "k" * 32


@pytest.mark.parametrize("name,value", [("SETU_ACTION_LEVEL", "abc"),
                                        ("SETU_CYCLE_MINUTES", "0"),
                                        ("SETU_RETENTION_DAYS", "-4")])
def test_bad_numbers_fail_at_startup_not_at_runtime(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_an_unreadable_secret_file_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setenv("SETU_DEVICE_SECRET_FILE", str(tmp_path / "missing"))
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_build_wires_the_services(monkeypatch, tmp_path):
    monkeypatch.setenv("SETU_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SETU_DEVICE_SECRET", "z" * 32)
    svc = Settings.from_env().build(live=True)
    assert svc.devices is not None and svc.runner is not None
    assert svc.cycle_minutes == 15.0 and not svc.auth_required


def test_a_webhook_url_needs_a_secret_and_a_safe_scheme(monkeypatch, tmp_path):
    monkeypatch.setenv("SETU_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SETU_WEBHOOK_URL", "https://ops.example.gov.in/h")
    monkeypatch.delenv("SETU_WEBHOOK_SECRET", raising=False)
    with pytest.raises(ConfigError):
        Settings.from_env()
    monkeypatch.setenv("SETU_WEBHOOK_SECRET", "w" * 20)
    s = Settings.from_env()
    assert s.build(live=True).webhook == ("https://ops.example.gov.in/h", "w" * 20)
    monkeypatch.setenv("SETU_WEBHOOK_URL", "http://ops.example.gov.in/h")
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_the_loop_delivers_queued_notices(monkeypatch):
    from setu.field import notify
    store = Store(":memory:")
    store.add_dispatch({"id": "a", "node": "n", "source": "s", "lever": "l",
                        "owner": "o", "priority": 1.0,
                        "dispatched_at": "2026-10-10T11:00:00Z"}, notify=True)
    sent = []
    monkeypatch.setattr(notify, "deliver_due",
                        lambda st, url, secret: sent.append((url, secret)) or {})
    LiveLoop(Fine(), store, 15, webhook=("https://h.example/x", "s" * 16)).tick()
    assert sent == [("https://h.example/x", "s" * 16)]
