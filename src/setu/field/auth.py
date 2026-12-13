"""Who is allowed to speak to the service.

Two kinds of caller, two mechanisms, because they fail differently:

* **A node** holds a token derived from a server secret and its own id, so a
  fleet is provisioned with one secret and a captured node cannot speak for a
  neighbour. Revoking one node means rotating the secret for that id's suffix
  (see `rotate`), not touching the fleet.
* **An operator** holds a random bearer token. Only its SHA-256 is stored, so a
  copy of the token file is not a copy of the keys. Roles are ordered:
  viewer < dispatcher < admin.

Comparison is constant-time throughout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

from ..errors import SetuError

ROLES = ("viewer", "dispatcher", "admin")


class AuthError(SetuError):
    pass


@dataclasses.dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def allows(self, needed: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(needed)


class DeviceAuth:
    """Per-node tokens derived from one fleet secret."""

    def __init__(self, secret: str | bytes, revoked: dict[str, int] | None = None):
        raw = secret.encode() if isinstance(secret, str) else secret
        if len(raw) < 16:
            raise AuthError("the device secret must be at least 16 bytes")
        self._secret = raw
        #: node -> generation. Bumping a node's generation invalidates its
        #: old token without touching any other node.
        self._gen = dict(revoked or {})

    def token_for(self, node: str) -> str:
        gen = self._gen.get(node, 0)
        msg = f"{node}\x00{gen}".encode()
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()[:40]

    def verify(self, node: str, token: str | None) -> bool:
        if not token:
            return False
        return hmac.compare_digest(self.token_for(node), token)

    def rotate(self, node: str) -> str:
        self._gen[node] = self._gen.get(node, 0) + 1
        return self.token_for(node)

    @property
    def generations(self) -> dict[str, int]:
        return dict(self._gen)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class OperatorAuth:
    """Bearer tokens for people. An empty registry means auth is not configured."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._entries: list[dict[str, str]] = []
        if self.path and self.path.exists():
            try:
                doc = json.loads(self.path.read_text(encoding="utf-8"))
                self._entries = list(doc["operators"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise AuthError(f"unreadable token file {self.path}: {exc}") from exc
            for e in self._entries:
                if e.get("role") not in ROLES or not e.get("sha256") or not e.get("name"):
                    raise AuthError(f"malformed operator entry in {self.path}")

    @property
    def configured(self) -> bool:
        return bool(self._entries)

    def names(self) -> list[dict[str, str]]:
        return [{"name": e["name"], "role": e["role"]} for e in self._entries]

    def create(self, name: str, role: str) -> str:
        """Add an operator and return the token, which is never stored."""
        if role not in ROLES:
            raise AuthError(f"role must be one of {ROLES}")
        if not name.strip() or any(e["name"] == name for e in self._entries):
            raise AuthError(f"operator {name!r} is empty or already exists")
        if self.path is None:
            raise AuthError("no token file configured")
        token = secrets.token_urlsafe(32)
        self._entries.append({"name": name, "role": role, "sha256": _digest(token)})
        self._write()
        return token

    def revoke(self, name: str) -> bool:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e["name"] != name]
        if len(self._entries) != before:
            self._write()
        return len(self._entries) != before

    def authenticate(self, token: str | None) -> Principal | None:
        if not token:
            return None
        digest = _digest(token)
        found: Principal | None = None
        # No early exit: the loop's duration must not reveal which row matched.
        for e in self._entries:
            if hmac.compare_digest(e["sha256"], digest):
                found = Principal(e["name"], e["role"])
        return found

    def _write(self) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"operators": self._entries}, indent=2),
                       encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.path)


def bearer(header: str | None) -> str | None:
    """The token from an `Authorization: Bearer ...` header, else None."""
    if not header:
        return None
    scheme, _, rest = header.partition(" ")
    return rest.strip() if scheme.lower() == "bearer" and rest.strip() else None
