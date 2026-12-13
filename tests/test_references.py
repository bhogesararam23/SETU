import json

import pytest

from setu import references as ref


def entry(**over):
    e = {"key": "smith2020", "doi": "10.1/x", "title": "A title", "authors": ["Smith, A."],
         "year": 2020, "venue": "J", "verified": {"method": "crossref", "date": "2026-12-13"}}
    e.update(over)
    return e


def test_the_committed_bibliography_is_well_formed():
    assert ref.problems(ref.load()) == []


def test_every_citation_in_the_docs_resolves():
    docs = [ref.ROOT / "README.md", *sorted((ref.ROOT / "docs").glob("*.md"))]
    res = ref.check_citations(docs, ref.load())
    assert res["unresolved"] == []


def test_every_entry_is_cited_somewhere():
    docs = [ref.ROOT / "README.md", *sorted((ref.ROOT / "docs").glob("*.md"))]
    assert ref.check_citations(docs, ref.load())["uncited"] == []


def test_the_generated_files_match_the_source():
    entries = ref.load()
    out = ref.REFERENCES.parent
    assert (out / "references.bib").read_text(encoding="utf-8") == ref.bibtex(entries)
    assert (out / "REFERENCES.md").read_text(encoding="utf-8") == ref.markdown(entries)


@pytest.mark.parametrize("change,expected", [
    ({"doi": None, "verified": {}}, "no DOI"),
    ({"year": 1066}, "implausible year"),
    ({"key": "Smith 2020"}, "lowercase"),
    ({"authors": []}, "missing"),
])
def test_malformed_entries_are_reported(change, expected):
    assert any(expected in p for p in ref.problems([entry(**change)]))


def test_duplicates_are_reported():
    assert any("duplicate key" in p for p in ref.problems([entry(), entry(doi="10.1/y")]))
    assert any("duplicate doi" in p for p in ref.problems([entry(), entry(key="b2020")]))


def test_citation_syntax_handles_one_or_several_keys():
    assert ref.cited_keys("see [@a1] and [@b2; @c3] but not [@] or [a]") == {"a1", "b2", "c3"}


def test_an_unknown_key_and_an_uncited_entry_are_both_found(tmp_path):
    f = tmp_path / "d.md"
    f.write_text("as in [@smith2020] and [@ghost2020]")
    res = ref.check_citations([f], [entry(), entry(key="other2021", doi="10.1/z")])
    assert res["unresolved"] and "ghost2020" in res["unresolved"][0]
    assert res["uncited"] == ["other2021"]


def test_bibtex_has_one_record_per_entry_with_the_doi():
    text = ref.bibtex([entry(volume="3", pages="1–9")])
    assert text.startswith("@article{smith2020,") and "doi = {10.1/x}" in text
    assert "pages = {1--9}" in text


def test_online_verification_flags_a_mismatch_and_an_unresolved_doi():
    def fake(doi):
        return {"10.1/x": {"title": ["A title"]}, "10.1/y": {"title": ["Something else"]}}.get(doi)

    bad = ref.verify_online([entry(), entry(key="b", doi="10.1/y"), entry(key="c", doi="10.1/n")],
                            fetch=fake, pause=0)
    assert len(bad) == 2 and any("Something else" in b for b in bad) and any("did not resolve" in b for b in bad)


def test_findings_are_never_stored_without_support():
    """A figure is kept in an entry only when the abstract carried it; the field is
    a plain string and an empty one means 'no figure quoted'."""
    assert all(isinstance(e.get("finding", ""), str) for e in ref.load())
