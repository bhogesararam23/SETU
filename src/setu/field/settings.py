"""Deployment configuration, read from the environment.

Everything a deployment varies is an environment variable with a documented
default, so the same image runs on a laptop and a municipal server and the
differences are visible in one place. Secrets can be given as `*_FILE` paths
so they never appear in a process listing.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from ..errors import ConfigError
from .auth import DeviceAuth, OperatorAuth
from .cycle import FieldConfig, FieldRunner
from .store import Store


def _secret(name: str) -> str | None:
    path = os.environ.get(f"{name}_FILE", "").strip()
    if path:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ConfigError(f"{name}_FILE={path} is unreadable: {exc}") from exc
    return os.environ.get(name, "").strip() or None


@dataclasses.dataclass(frozen=True)
class Settings:
    site: str = "rajkot"
    state_dir: Path = Path("var")
    db_path: Path | None = None
    operator_tokens: Path | None = None
    device_secret: str | None = None
    action_level: float = 15.0
    cycle_minutes: float = 15.0
    retention_days: float = 90.0
    webhook_url: str | None = None
    webhook_secret: str | None = None

    @property
    def database(self) -> Path:
        return self.db_path or self.state_dir / "setu.db"

    @classmethod
    def from_env(cls) -> "Settings":
        def num(name: str, default: float, lo: float, hi: float) -> float:
            raw = os.environ.get(name, "").strip()
            if not raw:
                return default
            try:
                value = float(raw)
            except ValueError as exc:
                raise ConfigError(f"{name}={raw!r} is not a number") from exc
            if not lo <= value <= hi:
                raise ConfigError(f"{name}={value} is outside [{lo}, {hi}]")
            return value

        state = Path(os.environ.get("SETU_STATE_DIR", "var"))
        db = os.environ.get("SETU_DB", "").strip()
        tokens = os.environ.get("SETU_OPERATOR_TOKENS", "").strip()
        hook = os.environ.get("SETU_WEBHOOK_URL", "").strip() or None
        hook_secret = _secret("SETU_WEBHOOK_SECRET")
        if hook:
            from .notify import validate_url
            validate_url(hook)
            if not hook_secret or len(hook_secret) < 16:
                raise ConfigError("SETU_WEBHOOK_URL needs SETU_WEBHOOK_SECRET "
                                  "(16+ chars) so receivers can verify notices")
        return cls(
            webhook_url=hook, webhook_secret=hook_secret,
            site=os.environ.get("SETU_SITE", "rajkot"),
            state_dir=state,
            db_path=Path(db) if db else None,
            operator_tokens=Path(tokens) if tokens else state / "operators.json",
            device_secret=_secret("SETU_DEVICE_SECRET"),
            action_level=num("SETU_ACTION_LEVEL", 15.0, 1.0, 500.0),
            cycle_minutes=num("SETU_CYCLE_MINUTES", 15.0, 1.0, 1440.0),
            retention_days=num("SETU_RETENTION_DAYS", 90.0, 1.0, 3650.0),
        )

    def build(self, *, live: bool = False):
        """The services the API needs. Imported lazily: serving needs FastAPI."""
        from ..api.field import FieldServices

        store = Store(self.database)
        devices = DeviceAuth(self.device_secret) if self.device_secret else None
        runner = None
        if live:
            runner = FieldRunner(store, FieldConfig(
                site=self.site, state_dir=self.state_dir,
                threshold=self.action_level,
                notify=bool(self.webhook_url)))
        return FieldServices(store=store, operators=OperatorAuth(self.operator_tokens),
                             devices=devices, runner=runner,
                             cycle_minutes=self.cycle_minutes if live else None,
                             retention_days=self.retention_days,
                             webhook=(self.webhook_url, self.webhook_secret)
                             if self.webhook_url else None)
