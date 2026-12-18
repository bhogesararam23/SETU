"""What produced a result: enough to rerun it, and to see when you cannot.

A manifest is written beside every study run. It records the commit and whether
the working tree was dirty (a dirty tree means the commit does not describe the
code that ran), the interpreter and the packages whose versions move numerical
results, the thread and hash-seed settings that make runs repeatable, the
command and seeds, and the input fingerprint. It carries a timestamp, which is
the one field two identical runs will not share, so nothing else is derived
from it.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "PyYAML")
ENV_KEYS = ("PYTHONHASHSEED", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "SETU_OFFLINE")


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(name: str) -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version(name)
    except (ImportError, PackageNotFoundError):
        return None


def build(*, command: Sequence[str] | str, fingerprint: str | None,
          seeds: Sequence[int] = (), extra: dict[str, Any] | None = None
          ) -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command if isinstance(command, str) else " ".join(command),
        "git": {"commit": _git("rev-parse", "HEAD"),
                "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
                # None means git was unavailable, which is not the same as clean.
                "dirty": None if status is None else bool(status)},
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {p: _version(p) for p in PACKAGES},
        "environment": {k: os.environ.get(k) for k in ENV_KEYS},
        "input_fingerprint": fingerprint, "seeds": [int(s) for s in seeds],
        **(extra or {}),
    }


def problems(manifest: dict[str, Any]) -> list[str]:
    """Reasons a result cannot be traced to the code that produced it."""
    out: list[str] = []
    git = manifest.get("git") or {}
    if not git.get("commit"):
        out.append("no commit recorded")
    if git.get("dirty"):
        out.append("the working tree was dirty: the commit does not describe the code that ran")
    if not manifest.get("input_fingerprint"):
        out.append("no input fingerprint")
    env = manifest.get("environment") or {}
    if env.get("PYTHONHASHSEED") != "0":
        out.append("PYTHONHASHSEED was not 0, so set iteration order may differ on a rerun")
    return out
