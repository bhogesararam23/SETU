import json
import subprocess
from pathlib import Path

import pytest
import yaml

from setu import cli, experiments as ex


def record(**over):
    doc = {
        "id": "X900", "title": "A test", "status": "preregistered",
        "registration": "prospective", "question": "Does it?",
        "hypotheses": [{"id": "H1", "statement": "It does.", "falsified_if": "It does not."}],
        "unit_of_inference": "node", "analysis": {"test": "sign-flip"},
        "boundaries": ["does not estimate seed variance"], "command": "python -m setu study",
    }
    doc.update(over)
    return doc


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                        "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(root)})


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "experiments").mkdir()
    return tmp_path


def write(root, rec, name="X900-test.yaml"):
    p = root / "experiments" / name
    p.write_text(yaml.safe_dump(rec))
    return p


def commit(root, msg):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)


def checks(root):
    return {c.name: c for c in ex.verify_all(root / "experiments", root)}


def test_a_well_formed_plan_verifies(repo):
    write(repo, record())
    c = checks(repo)
    assert all(v.status == "ok" for v in c.values()), c
    assert "preregistered_claims_nothing" in c


@pytest.mark.parametrize("drop", ["unit_of_inference", "boundaries", "analysis"])
def test_a_missing_required_field_fails(repo, drop):
    rec = record()
    rec.pop(drop)
    write(repo, rec)
    assert checks(repo)["well_formed"].status == "fail"


def test_an_unfalsifiable_hypothesis_fails(repo):
    write(repo, record(hypotheses=[{"id": "H1", "statement": "It works."}]))
    assert checks(repo)["hypotheses_falsifiable"].status == "fail"


def test_id_must_match_the_filename(repo):
    write(repo, record(id="X901"), name="X900-test.yaml")
    assert checks(repo)["id_matches_file"].status == "fail"


def test_an_unrun_record_may_not_point_at_results(repo):
    write(repo, record(status="unrun", results=["results/a.json"]))
    assert checks(repo)["unrun_claims_nothing"].status == "fail"
    write(repo, record(status="unrun"))
    assert checks(repo)["unrun_claims_nothing"].status == "ok"


def measured(**over):
    return record(status="measured", results=["results/a.json"],
                  inputs={"fingerprint": "abc123"},
                  outcomes={"H1": {"result": "supported", "evidence": "results/a.json"}}, **over)


def test_a_measured_record_needs_existing_results_with_the_declared_fingerprint(repo):
    write(repo, measured())
    assert checks(repo)["results_exist"].status == "fail"
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "zzz"}))
    assert checks(repo)["fingerprint_matches"].status == "fail"
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    c = checks(repo)
    assert c["results_exist"].status == "ok" and c["fingerprint_matches"].status == "ok"


def test_every_hypothesis_needs_a_stated_outcome(repo):
    rec = measured()
    rec["outcomes"] = {"H1": {"result": "maybe", "evidence": "x"}}
    write(repo, rec)
    assert checks(repo)["every_hypothesis_has_an_outcome"].status == "fail"


def test_registration_must_precede_results_in_history(repo):
    write(repo, record())
    commit(repo, "register")
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    write(repo, measured())
    commit(repo, "results")
    assert checks(repo)["registered_before_results"].status == "ok"


def test_a_record_added_in_the_same_commit_as_its_results_is_not_a_preregistration(repo):
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    write(repo, measured())
    commit(repo, "both at once")
    c = checks(repo)["registered_before_results"]
    assert c.status == "fail"


def test_a_record_added_after_its_results_fails(repo):
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    commit(repo, "results first")
    write(repo, measured())
    commit(repo, "record later")
    assert checks(repo)["registered_before_results"].status == "fail"


def test_a_shallow_history_is_skipped_not_passed(repo, monkeypatch):
    write(repo, record())
    commit(repo, "register")
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    write(repo, measured())
    commit(repo, "results")
    monkeypatch.setattr(ex, "_is_shallow", lambda root: True)
    assert checks(repo)["registered_before_results"].status == "skipped"


def test_a_retrospective_record_must_say_why(repo):
    (repo / "results").mkdir()
    (repo / "results/a.json").write_text(json.dumps({"fingerprint": "abc123"}))
    write(repo, measured(registration_note=None) | {"registration": "retrospective"})
    assert checks(repo)["retrospective_is_labelled"].status == "fail"
    write(repo, measured() | {"registration": "retrospective",
                              "registration_note": "designed after the first run"})
    c = checks(repo)
    assert c["retrospective_is_labelled"].status == "ok" and "registered_before_results" not in c


def test_duplicate_ids_are_reported(repo):
    write(repo, record(), name="X900-a.yaml")
    write(repo, record(), name="X900-b.yaml")
    assert any(c.name == "unique_ids" and c.status == "fail"
               for c in ex.verify_all(repo / "experiments", repo))


def test_the_committed_registry_verifies():
    """The repository's own records, against the repository itself."""
    bad = [c for c in ex.verify_all() if c.status == "fail"]
    assert not bad, bad


def test_cli_lists_and_verifies(capsys):
    assert cli.main(["experiments", "list"]) == 0
    assert "X001" in capsys.readouterr().out
    assert cli.main(["experiments", "verify"]) == 0


def test_shared_provenance_supplies_the_fingerprint_but_is_exempt_from_ordering(repo):
    (repo / "results").mkdir()
    (repo / "results/prov.json").write_text(json.dumps({"fingerprint": "abc123"}))
    commit(repo, "provenance is older than any experiment")
    write(repo, record())
    commit(repo, "register")
    (repo / "results/a.json").write_text(json.dumps({"rows": 1}))
    write(repo, measured(provenance="results/prov.json"))
    commit(repo, "results")
    c = checks(repo)
    assert c["fingerprint_matches"].status == "ok"
    assert c["registered_before_results"].status == "ok"


def test_a_boundary_that_yaml_parsed_as_a_mapping_is_rejected(repo):
    rec = record()
    rec["boundaries"] = [{"Only PM2.5 is available": "no size bins"}]
    write(repo, rec)
    assert checks(repo)["boundaries_stated"].status == "fail"
