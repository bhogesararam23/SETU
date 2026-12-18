"""X012 multi-seed + untuned twin: structure and selection of untuned rates."""

from setu.study import multi_seed


def test_untuned_rates_differ_from_tuned_defaults():
    from setu.twin import TwinConfig
    cfg = TwinConfig()
    for key, val in multi_seed.UNTUNED.items():
        assert getattr(cfg, key) != val, f"{key} still at untuned value {val}"


def test_multi_seed_refuses_fewer_than_ten_seeds(monkeypatch):
    monkeypatch.setattr(multi_seed, "run", multi_seed.run)
    try:
        multi_seed.run(seeds=(1, 2, 3), pipeline_run=lambda *a, **k: None)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "ten" in str(exc).lower()


def test_share_vs_bands_flags_an_outside_source():
    bands = multi_seed._share_vs_bands({
        "road_dust": 0.90, "construction": 0.05, "open_burning": 0.05,
        "secondary": 0.20, "traffic_combustion": 0.10})
    assert bands["any_outside"] is True
    assert "road_dust" in bands["outside"]


def test_summarise_seeds_reports_ci_and_extrema():
    per = {
        1: {"attribution_accuracy": 0.5, "dispatches": 10.0},
        2: {"attribution_accuracy": 0.6, "dispatches": 12.0},
        3: {"attribution_accuracy": 0.7, "dispatches": 8.0},
    }
    out = multi_seed._summarise_seeds(per)
    assert out["attribution_accuracy"]["min"] == 0.5
    assert out["attribution_accuracy"]["max"] == 0.7
    assert out["dispatches"]["n"] == 3


def test_multi_seed_run_with_stub_pipeline(monkeypatch):
    class FakeResult:
        products = {}
        calibration = [{"after": {"mae": 2.0}, "before": {"mae": 4.0},
                        "interval_coverage": 0.8}]
        attribution = {"accuracy": 0.55}
        response = {"actions": 3, "nodes_quarantined": 0}
        forecast = [{"horizon_h": 1, "skill_vs_persistence": -0.01}]

    calls = {"n": 0}

    def fake_run(*a, **k):
        calls["n"] += 1
        return FakeResult()

    monkeypatch.setattr(multi_seed.robustness, "headline",
                        lambda result: {
                            "attribution_accuracy": 0.55,
                            "calibration_mae_after": 2.0,
                            "calibration_mae_before": 4.0,
                            "dispatches": 3.0,
                            "nodes_quarantined": 0.0,
                        })
    monkeypatch.setattr(multi_seed, "_label_shares",
                        lambda result: {"road_dust": 0.5, "construction": 0.1,
                                        "open_burning": 0.1, "secondary": 0.2,
                                        "traffic_combustion": 0.1})
    seeds = multi_seed.SEEDS
    out = multi_seed.run(seeds=seeds, nodes=4, days=10, threshold=15.0,
                         pipeline_run=fake_run, log=lambda m: None)
    assert calls["n"] == 2 * len(seeds)
    assert out["H1_attribution_above_chance"]["within_bound"] is True
    assert "tuned" in out and "untuned" in out
