import json
import sys

import pytest

from setu import cli
from setu.field.auth import DeviceAuth, OperatorAuth


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SETU_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("SETU_DEVICE_SECRET", "q" * 32)
    monkeypatch.delenv("SETU_DB", raising=False)
    monkeypatch.delenv("SETU_OPERATOR_TOKENS", raising=False)
    return tmp_path


def test_token_lifecycle(env, capsys):
    assert cli.main(["token", "create", "--name", "asha", "--role", "dispatcher"]) == 0
    token = capsys.readouterr().out.strip().splitlines()[-1]
    assert OperatorAuth(env / "operators.json").authenticate(token).role == "dispatcher"
    assert cli.main(["token", "list"]) == 0
    assert "asha" in capsys.readouterr().out
    assert cli.main(["token", "revoke", "--name", "asha"]) == 0
    assert cli.main(["token", "revoke", "--name", "asha"]) == 1
    assert cli.main(["token", "create"]) == 2


def test_provision_prints_the_token_a_node_must_use(env, capsys):
    assert cli.main(["provision-node", "rajkot-07"]) == 0
    assert capsys.readouterr().out.strip() == DeviceAuth("q" * 32).token_for("rajkot-07")


def test_provision_needs_a_secret(env, monkeypatch, capsys):
    monkeypatch.delenv("SETU_DEVICE_SECRET")
    assert cli.main(["provision-node", "rajkot-07"]) == 2


def test_doctor_flags_what_is_missing_and_fails_on_nothing_critical(env, capsys):
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "[warn] operator_auth" in out and "[ ok ] database" in out
    assert "no co-located reference" in out


def test_doctor_fails_on_an_unwritable_state_dir(env, monkeypatch, capsys):
    blocker = env / "file"
    blocker.write_text("x")
    monkeypatch.setenv("SETU_STATE_DIR", str(blocker / "sub"))
    assert cli.main(["doctor"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_serve_refuses_a_public_bind_without_operator_tokens(env, monkeypatch, capsys):
    called = []
    monkeypatch.setitem(sys.modules, "uvicorn",
                        type("U", (), {"run": staticmethod(lambda *a, **k: called.append(1))}))
    assert cli.main(["serve", "--field", "--host", "0.0.0.0"]) == 2
    assert "refusing to bind" in capsys.readouterr().err and not called
    cli.main(["token", "create", "--name", "a", "--role", "admin"])
    assert cli.main(["serve", "--field", "--host", "0.0.0.0"]) == 0 and called
    assert cli.main(["serve", "--field", "--host", "127.0.0.1"]) == 0


def test_cycle_rejects_an_instant_without_an_offset(env, capsys):
    assert cli.main(["cycle", "--at", "2026-10-10T18:40:00"]) == 2
