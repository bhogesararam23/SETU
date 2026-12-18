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
from collections.abc import Mapping
from pathlib import Path

from ..errors import SetuError

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("SETU_DATA_DIR", ROOT / "data" / "external"))


class DatasetError(SetuError):
    pass


#: Named co-location datasets used as evidence. Keys are stable study names;
#: each entry pins every file by SHA-256. Add here before a study reads a
#: record so the pin travels with the code that depends on it.
DATASETS: dict[str, dict[str, object]] = {
    "casari_sps30_turin": {
        "record": "10037781",
        "doi": "10.5281/zenodo.10037781",
        "license": "CC-BY-4.0",
        "title": "AirMLP SPS30 vs Tecora reference (Turin)",
        "sensor_family": "SPS30",
        "files": {
            "ari-1727.csv": "ea9b0dec1bc4f49a73cd3e6b1a4d5e5e4e1d18e2f4d297b437335762d308a21c",
            "ari-1885.csv": "a887f872279959944853f20a43ba3e5b57143a09f6c78d77157b1de44c53e62c",
            "ari-1952.csv": "888524596baa0ccd83c40e7bbace18c00718d8bf7095acb8c78300df074c6bf9",
            "ari-1953.csv": "201e9fa2e40b815770a29dfe87483048f11e02c90e5f53a4971fe5295f0e6af1",
            "ari-2049.csv": "fd5cffcaf94e2c269a93ff0bb6bc8d3ec0a636317af88c66d9f9c9b2b2ab9a25",
            "rf_1.csv": "135c3b844c67c376ed2d832c7baef213765363e98275408d73f4406db5245c8e",
            "rf_2.csv": "1bca6b6273142fff7d307f08bf931733a7d3400ef0d8a28e921af814e519c17e",
        },
    },
    "si_pms5003_calgary": {
        "record": "3473833",
        "doi": "10.5281/zenodo.3473833",
        "license": "CC-BY-4.0",
        "title": "Plantower PMS5003 vs AirShed reference (Calgary)",
        "sensor_family": "PMS5003",
        "files": {
            "RH_T_Rolling.csv": "835d08e31a99bb9cf23dd1597f4cbddb037ba28175ab58de24b40c74ab8f0449",
            "Sensor_SHARP_Rolling.csv": "bf07f1f94f7449918e7d08b890d5aa83290196254f30c80942fcaa825475405e",
        },
    },
    "madrid_hyperlocal": {
        "record": "8296866",
        "doi": "10.5281/zenodo.8296866",
        "license": "CC-BY-4.0",
        "title": "Madrid hyperlocal IoT vs city reference stations",
        "sensor_family": "hyperlocal_iot",
        "files": {
            "EscuelasAguirre.csv": "34ff0a2284d4f647cd27fa24f92457b752fd220268154a42f68481b028be13cb",
            "CuatroCaminos.csv": "ce43e232f2cfee0030718a6d75b10db31691f0701985046c97a8ab2ced6a710d",
            "MobileUnit.csv": "0df9ebc7760b63982159029ef3e1ba0c7d24291c15e16e4b2b70618a7b6700bd",
        },
    },
    "pyonair_southampton_fire": {
        "record": "3691933",
        "doi": "10.5281/zenodo.3691933",
        "license": "CC-BY-4.0",
        "title": "PyonAir SPS030+PMS5003 vs FIDAS (Southampton fire event)",
        "sensor_family": "SPS030+PMS5003",
        "files": {
            "SPS_PMS_fire.csv": "2af70466f48648bbe2ef3e17d9150cb86edd2abcbf0efcea452134d0033c93b1",
            "fidas_15min.csv": "98c84eee945f2618f0a857cb272e486159ce358a328a978dc00d31e2df4d1706",
        },
    },
}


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


def ensure_dataset(name: str, *, directory: Path | None = None,
                   timeout: float = 120.0) -> Path:
    """Resolve a named entry in DATASETS and ensure its pinned files."""
    if name not in DATASETS:
        raise DatasetError(f"unknown Zenodo dataset {name!r}; known: "
                           f"{sorted(DATASETS)}")
    meta = DATASETS[name]
    return ensure(str(meta["record"]), meta["files"],  # type: ignore[arg-type]
                  directory=directory, timeout=timeout)


def catalog() -> list[dict[str, object]]:
    """Machine-readable list of pinned datasets (no local paths)."""
    out: list[dict[str, object]] = []
    for name, meta in sorted(DATASETS.items()):
        files = meta["files"]
        assert isinstance(files, dict)
        out.append({
            "name": name,
            "record": meta["record"],
            "doi": meta["doi"],
            "license": meta["license"],
            "title": meta["title"],
            "sensor_family": meta["sensor_family"],
            "files": sorted(files),
        })
    return out
