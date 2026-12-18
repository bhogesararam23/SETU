"""Small targeted tests to keep the coverage floor honest."""



from setu.io import sources
from setu.study import evidence_map, manifest, misspecification
from setu.twin import humidity_corrected


def test_humidity_corrected_accepts_scalar_rh():
    out = humidity_corrected([10.0, 10.0], 50.0)
    assert len(out) == 2
    assert out[0] < 10.0


def test_probe_records_connection_failures(monkeypatch):
    monkeypatch.delenv("SETU_OFFLINE", raising=False)

    class Sess:
        def get(self, url, timeout=8.0):
            raise ConnectionError("down")

    class Cache:
        session = Sess()

    p = sources._probe("x", "https://example.com/a", Cache(), 1.0)  # type: ignore[arg-type]
    assert p.reachable is False
    assert "ConnectionError" in p.note


def test_manifest_problems_flag_a_dirty_tree():
    issues = manifest.problems({"git": {"commit": "abc", "dirty": True}})
    assert any("dirty" in i for i in issues)


def test_evidence_map_renders_from_records():
    records = [{
        "id": "X999", "status": "measured", "registration": "prospective",
        "hypotheses": [{"id": "H1", "statement": "s", "falsified_if": "f"}],
        "outcomes": {"H1": {"result": "supported"}},
        "boundaries": ["b"], "unit_of_inference": "u",
    }]
    text = evidence_map.render(records)
    assert "X999" in text and "supported" in text


def test_misspecification_settings_include_base_and_perturbations():
    rows = misspecification.settings()
    assert rows[0] == ("base", None)
    assert any(name == "hygroscopic_b" for name, _ in rows)


def test_tables_write_creates_csvs(tmp_path):
    from setu.study import tables
    paths = tables.write({"forecast_honesty": {
        "horizons": {"1": {"skill_vs_persistence": -0.01, "skill_vs_diurnal": 0.5,
                           "interval_coverage": 0.8, "interval_width": 4.0, "n": 10}},
        "H1_skill_vs_persistence_positive": {"within_bound": False},
        "H2_skill_vs_diurnal_positive": {"within_bound": True},
        "H3_coverage_near_nominal": {"within_bound": True},
    }}, tmp_path)
    assert any(p.name.startswith("forecast_honesty") for p in paths)


def test_runner_load_returns_empty_when_missing(tmp_path):
    from setu.study import runner
    assert runner.load(tmp_path) == {}


def test_main_module_imports():
    import setu.__main__  # noqa: F401
