"""Tables, figures, the evidence map and the manifest, from the committed results."""

import json

import pytest

from setu import experiments as ex
from setu.report import RESULTS_DIR
from setu.study import evidence_map, figures, manifest, runner, tables

pytestmark = pytest.mark.skipif(
    not (RESULTS_DIR / "study" / "calibration.json").exists(),
    reason="no committed study output")


@pytest.fixture(scope="module")
def results():
    return runner.load(RESULTS_DIR)


def test_tables_are_byte_identical_when_regenerated(results, tmp_path):
    a, b = tables.build(results), tables.build(json.loads(json.dumps(results)))
    assert a == b and a
    assert all(text.endswith("\n") and "\r" not in text for text in a.values())


def test_the_contrast_table_carries_unit_test_and_family(results):
    lines = tables.build(results)["contrasts.csv"].splitlines()
    header = lines[0].split(",")
    assert {"unit", "p_floor", "p_holm", "holm_family"} <= set(header)
    assert len(lines) - 1 == len(results["calibration"]["contrasts"]) + len(results["attribution"]["contrasts"])
    assert all(row.split(",")[header.index("unit")] == "node" for row in lines[1:])


def test_a_missing_value_is_an_empty_cell_not_a_zero():
    assert tables._csv(["a", "b"], [[None, 0.0]]) == "a,b\n,0\n"
    assert tables._csv(["a"], [[True]]) == "a\ntrue\n"


def test_figures_are_valid_and_reproducible(results, tmp_path):
    first = {p.name: p.read_bytes() for p in figures.build(results, tmp_path / "a")}
    second = {p.name: p.read_bytes() for p in figures.build(results, tmp_path / "b")}
    assert first == second
    assert "contrasts.svg" in first and "sensitivity.svg" in first
    for name, data in first.items():
        assert data.lstrip().startswith(b"<?xml") and b"<svg" in data, name
        assert b"<dc:date>" not in data, "a date in the file makes it irreproducible"


def test_the_evidence_map_lists_every_hypothesis_including_the_failures():
    records = ex.load_all()
    text = evidence_map.render(records)
    for rec in records:
        for h in rec["hypotheses"]:
            assert f"{rec['id']} {h['id']}" in text
    assert "falsified" in text and "retrospective" in text
    assert text.count("| X") == sum(len(r["hypotheses"]) for r in records)


def test_the_committed_evidence_map_matches_its_records():
    path = RESULTS_DIR / "EVIDENCE.md"
    if not path.exists():
        pytest.skip("figures have not been generated")
    assert path.read_text(encoding="utf-8") == evidence_map.render(ex.load_all())


def test_a_manifest_names_what_it_needs_to_be_traceable():
    m = manifest.build(command="x", fingerprint="abc", seeds=[7, 1])
    assert m["seeds"] == [7, 1] and m["input_fingerprint"] == "abc"
    assert "numpy" in m["packages"] and m["git"]["commit"]


@pytest.mark.parametrize("change,expected", [
    ({"git": {"commit": None, "dirty": False}}, "no commit"),
    ({"git": {"commit": "abc", "dirty": True}}, "dirty"),
    ({"input_fingerprint": None}, "fingerprint"),
    ({"environment": {"PYTHONHASHSEED": "1"}}, "PYTHONHASHSEED"),
])
def test_untraceable_manifests_are_reported(change, expected):
    good = {"git": {"commit": "abc", "dirty": False}, "input_fingerprint": "f",
            "environment": {"PYTHONHASHSEED": "0"}}
    assert manifest.problems(good) == []
    issues = manifest.problems({**good, **change})
    assert any(expected in i for i in issues)


def test_a_partial_run_replaces_only_its_own_manifest_entries(tmp_path):
    runner.write_manifest({"command": "a"}, ["calibration", "attribution"], tmp_path)
    path = runner.write_manifest({"command": "b"}, ["attribution"], tmp_path)
    runs = json.loads(path.read_text())["runs"]
    assert runs["calibration"]["command"] == "a" and runs["attribution"]["command"] == "b"
