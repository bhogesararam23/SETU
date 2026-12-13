"""The committed study report is generated, so it must agree with its own JSON."""

import json

import pytest

from setu import cli
from setu.report import RESULTS_DIR
from setu.study import runner

HAVE = (RESULTS_DIR / "study" / "calibration.json").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="no committed study output")


def test_the_report_is_the_render_of_the_committed_json():
    text = (RESULTS_DIR / "STUDY.md").read_text(encoding="utf-8")
    assert runner.render(runner.load()) == text


def test_every_study_is_present_and_marked_as_a_twin_result():
    results = runner.load()
    assert set(runner.STUDIES) <= set(results)
    text = runner.render(results)
    assert "None is a field measurement" in text
    assert "upper bound, not a forecast" in text          # the calibration caveat


def test_verdict_wording_has_three_outcomes_not_two():
    results = runner.load()
    # time of day genuinely hurts out of sample in the committed run; the report
    # must say "worse" rather than lumping it with "not distinguishable".
    gain = results["attribution"]["contrasts"]["full_minus_without_time_of_day"]
    assert gain["ci_high"] < 0
    assert "full worse" in runner.render(results)


def test_json_is_stable_and_sorted():
    raw = (RESULTS_DIR / "study" / "sensitivity.json").read_text(encoding="utf-8")
    assert raw == json.dumps(json.loads(raw), indent=2, sort_keys=True) + "\n"


def test_render_only_rebuilds_the_report_from_json_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)
    (tmp_path / "study").mkdir()
    for p in (RESULTS_DIR / "study").glob("*.json"):
        (tmp_path / "study" / p.name).write_text(p.read_text())
    assert cli.main(["study", "--render-only"]) == 0
    assert (tmp_path / "STUDY.md").read_text() == (RESULTS_DIR / "STUDY.md").read_text()


def test_render_only_with_nothing_on_disk_is_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESULTS_DIR", tmp_path)
    assert cli.main(["study", "--render-only"]) == 2
