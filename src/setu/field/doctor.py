"""`setu doctor`: is this deployment fit to be left running?

Each check returns a status and a sentence an operator can act on. `fail`
means the service cannot do its job; `warn` means it can but should not be
trusted blindly; `ok` needs no comment.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import attribution_path
from .settings import Settings
from .store import Store

CRITICAL_IMPORTS = ("numpy", "pandas", "sklearn", "joblib", "yaml", "requests",
                    "fastapi", "uvicorn", "pydantic")


def _check(name: str, status: str, detail: str) -> dict[str, Any]:
    return {"check": name, "status": status, "detail": detail}


def run_checks(settings: Settings, *, now: datetime | None = None
               ) -> list[dict[str, Any]]:
    now = now or datetime.now(timezone.utc)
    out: list[dict[str, Any]] = []

    ok = sys.version_info >= (3, 10)
    out.append(_check("python", "ok" if ok else "fail",
                      f"{sys.version.split()[0]} (needs >= 3.10)"))
    missing = []
    for mod in CRITICAL_IMPORTS:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)
    out.append(_check("dependencies", "fail" if missing else "ok",
                      f"missing: {', '.join(missing)}" if missing
                      else "all runtime dependencies import"))

    state = settings.state_dir
    try:
        state.mkdir(parents=True, exist_ok=True)
        probe = state / ".write-test"
        probe.write_text("x")
        probe.unlink()
        out.append(_check("state_dir", "ok", f"{state} is writable"))
    except OSError as exc:
        out.append(_check("state_dir", "fail", f"{state} is not writable: {exc}"))
        return out
    free_gb = shutil.disk_usage(state).free / 1e9
    out.append(_check("disk", "ok" if free_gb >= 1.0 else "warn",
                      f"{free_gb:.1f} GB free"))

    store = None
    try:
        store = Store(settings.database)
        integ = store.integrity()
        out.append(_check("database", "ok" if integ == "ok" else "fail",
                          f"{settings.database}: integrity {integ}"))
    except Exception as exc:  # noqa: BLE001 - report, don't crash the doctor
        out.append(_check("database", "fail", f"cannot open store: {exc}"))

    out.append(_check(
        "device_secret", "ok" if settings.device_secret else "warn",
        "set" if settings.device_secret else
        "SETU_DEVICE_SECRET is unset: nodes cannot submit frames"))
    try:
        from .auth import OperatorAuth
        ops = OperatorAuth(settings.operator_tokens)
        out.append(_check(
            "operator_auth", "ok" if ops.configured else "warn",
            f"{len(ops.names())} operator(s)" if ops.configured else
            "no operator tokens: the console is open, so bind loopback only "
            "(`setu token create` to secure it)"))
    except Exception as exc:  # noqa: BLE001
        out.append(_check("operator_auth", "fail", str(exc)))

    art = attribution_path(state)
    out.append(_check("attribution_model", "ok" if art.exists() else "warn",
                      "cached" if art.exists() else
                      "not trained yet; the first cycle trains it (about 10 s)"))
    refs = list((state / "reference").glob("*.csv")) if (state / "reference").exists() else []
    out.append(_check(
        "co_location", "ok" if refs else "warn",
        f"{len(refs)} node(s) have a reference series" if refs else
        "no co-located reference series: every node is calibrated provisionally"))

    if store is not None:
        last = store.last_cycle()
        if last is None:
            out.append(_check("cycle", "warn", "no cycle has run yet"))
        else:
            age = (now - datetime.fromisoformat(last["at"].replace("Z", "+00:00"))
                   ).total_seconds() / 60
            stale = age > settings.cycle_minutes * 3
            out.append(_check("cycle", "fail" if last.get("failed") else
                              ("warn" if stale else "ok"),
                              f"last cycle {age:.0f} min ago"
                              + (f", failed: {last['error']}" if last.get("failed") else "")))
        status = store.node_status(now)
        offline = [s["node"] for s in status if not s["online"]]
        out.append(_check(
            "fleet", "warn" if offline and len(offline) == len(status) else "ok",
            f"{len(status) - len(offline)}/{len(status)} nodes online"
            if status else "no node has reported"))
        from .faults import detect
        findings = detect(store, now=now)
        out.append(_check(
            "fleet_faults", "warn" if findings else "ok",
            "; ".join(f"{f.node}: {f.fault}" for f in findings) if findings
            else "no node fault detected"))
        store.close()
    return out


def worst(checks: list[dict[str, Any]]) -> str:
    states = {c["status"] for c in checks}
    return "fail" if "fail" in states else "warn" if "warn" in states else "ok"
