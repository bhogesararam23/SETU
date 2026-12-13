"""Open datasets from Zenodo, pinned by checksum.

A dataset used as evidence has to be the same bytes next time. Each file is
fetched once into `data/external/<record>/`, checked against a SHA-256 pinned in
the code, and read from there afterwards (so offline reruns work). A file that
does not match its pin is refused, not repaired.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Mapping

from ..errors import SetuError

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SETU_DATA_DIR", ROOT / "data" / "external"))


class DatasetError(SetuError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure(record: str, files: Mapping[str, str], *, directory: Path | None = None,
           timeout: float = 120.0) -> Path:
    """The directory holding `files` ({name: sha256}) for a Zenodo record.

    Missing files are downloaded unless SETU_OFFLINE is set; any file whose
    checksum disagrees with its pin raises.
    """
    target = (directory or DATA_DIR) / f"zenodo-{record}"
    target.mkdir(parents=True, exist_ok=True)
    offline = os.environ.get("SETU_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    for name, want in files.items():
        path = target / name
        if not path.exists():
            if offline:
                raise DatasetError(f"{path} is missing and SETU_OFFLINE is set; fetch "
                                   f"zenodo.org/records/{record} once to cache it")
            url = f"https://zenodo.org/api/records/{record}/files/{name}/content"
            try:
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    path.write_bytes(resp.read())
            except OSError as exc:
                raise DatasetError(f"could not fetch {url}: {exc}") from exc
        got = sha256(path)
        if got != want:
            raise DatasetError(f"{path}: sha256 {got[:12]}... does not match the pinned "
                               f"{want[:12]}...; the file changed or is corrupt")
    return target
