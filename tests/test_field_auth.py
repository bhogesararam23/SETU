import json
import stat

import pytest

from setu.field.auth import (AuthError, DeviceAuth, OperatorAuth, Principal,
                             bearer)

SECRET = "x" * 32


def test_device_tokens_are_per_node_and_stable():
    a = DeviceAuth(SECRET)
    assert a.token_for("rajkot-01") == DeviceAuth(SECRET).token_for("rajkot-01")
    assert a.token_for("rajkot-01") != a.token_for("rajkot-02")
    assert a.verify("rajkot-01", a.token_for("rajkot-01"))
    assert not a.verify("rajkot-02", a.token_for("rajkot-01"))
    assert not a.verify("rajkot-01", None) and not a.verify("rajkot-01", "")


def test_a_short_secret_is_refused():
    with pytest.raises(AuthError):
        DeviceAuth("short")


def test_rotating_one_node_leaves_the_rest_alone():
    a = DeviceAuth(SECRET)
    old, other = a.token_for("n1"), a.token_for("n2")
    new = a.rotate("n1")
    assert new != old and not a.verify("n1", old) and a.verify("n1", new)
    assert a.verify("n2", other)


def test_operator_tokens_are_stored_hashed(tmp_path):
    path = tmp_path / "ops.json"
    ops = OperatorAuth(path)
    assert not ops.configured
    token = ops.create("asha", "dispatcher")
    assert token not in path.read_text()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    again = OperatorAuth(path)
    assert again.authenticate(token) == Principal("asha", "dispatcher")
    assert again.authenticate(token + "x") is None
    assert again.authenticate(None) is None


def test_roles_are_ordered():
    assert Principal("a", "admin").allows("dispatcher")
    assert Principal("a", "dispatcher").allows("viewer")
    assert not Principal("a", "viewer").allows("dispatcher")


def test_duplicates_bad_roles_and_revocation(tmp_path):
    ops = OperatorAuth(tmp_path / "o.json")
    t = ops.create("asha", "viewer")
    with pytest.raises(AuthError):
        ops.create("asha", "admin")
    with pytest.raises(AuthError):
        ops.create("bo", "root")
    assert ops.revoke("asha") and ops.authenticate(t) is None
    assert not ops.revoke("asha")


def test_a_corrupt_token_file_fails_loudly(tmp_path):
    p = tmp_path / "o.json"
    p.write_text("{not json")
    with pytest.raises(AuthError):
        OperatorAuth(p)
    p.write_text(json.dumps({"operators": [{"name": "a", "role": "god", "sha256": "x"}]}))
    with pytest.raises(AuthError):
        OperatorAuth(p)


def test_bearer_parsing():
    assert bearer("Bearer abc") == "abc" and bearer("bearer  abc ") == "abc"
    assert bearer("Basic abc") is None and bearer(None) is None
    assert bearer("Bearer ") is None
