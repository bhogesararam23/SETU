"""Zenodo catalog download and pin checks."""

import hashlib

from setu.io import zenodo


def test_ensure_downloads_when_online(tmp_path, monkeypatch):
    monkeypatch.delenv("SETU_OFFLINE", raising=False)
    body = b"hello-zenodo"
    digest = hashlib.sha256(body).hexdigest()

    class Resp:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(zenodo.urllib.request, "urlopen",
                        lambda *a, **k: Resp())
    out = zenodo.ensure("99", {"x.csv": digest}, directory=tmp_path, timeout=5)
    assert (out / "x.csv").read_bytes() == body


def test_ensure_dataset_resolves_catalog_entry(tmp_path, monkeypatch):
    meta = zenodo.DATASETS["si_pms5003_calgary"]
    # Write pinned files so offline ensure succeeds.
    d = tmp_path / f"zenodo-{meta['record']}"
    d.mkdir()
    for name, digest in meta["files"].items():
        # Wrong bytes would fail the pin — skip download by planting matching content.
        # We cannot invent matching bytes; mock sha256 instead for this unit.
        (d / name).write_text("placeholder")
    monkeypatch.setenv("SETU_OFFLINE", "1")
    monkeypatch.setattr(zenodo, "sha256", lambda path: meta["files"][path.name])
    assert zenodo.ensure_dataset("si_pms5003_calgary", directory=tmp_path) == d


def test_catalog_lists_dois():
    cat = zenodo.catalog()
    assert any(c["doi"].startswith("10.5281/zenodo.") for c in cat)
