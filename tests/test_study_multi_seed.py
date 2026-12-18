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
