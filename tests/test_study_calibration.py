import numpy as np
import pandas as pd
import pytest

from setu.study import calibration_cv as cv
from setu.study.stats import bootstrap_ci, paired_diff_ci, summarise


def test_folds_are_forward_only_and_do_not_overlap():
    folds = cv.forward_folds(1000, folds=5, min_train_frac=0.4)
    assert len(folds) == 5
    for tr, te in folds:
        assert tr.start == 0 and tr.stop == te.start     # train strictly precedes test
    stops = [te.stop for _, te in folds]
    assert stops == sorted(stops) and stops[-1] == 1000
    assert all(a[1].stop == b[1].start for a, b in zip(folds, folds[1:]))


def test_fold_arguments_are_validated():
    with pytest.raises(ValueError):
        cv.forward_folds(100, folds=0)
    with pytest.raises(ValueError):
        cv.forward_folds(100, min_train_frac=1.0)


def test_perfect_estimates_meet_every_epa_target():
    ref = np.linspace(5, 80, 200)
    m = cv.block_metrics(ref, ref.copy())
    assert m["mae"] == 0 and m["r2"] == pytest.approx(1.0)
    assert m["slope"] == pytest.approx(1.0) and all(cv.meets_epa(m).values())


def test_a_biased_estimate_fails_the_intercept_and_the_error_targets():
    rng = np.random.default_rng(1)
    ref = rng.uniform(5, 60, 300)
    m = cv.block_metrics(ref, ref + 12.0)
    verdict = cv.meets_epa(m)
    assert not verdict["intercept"] and not verdict["all"]
    assert m["bias"] == pytest.approx(12.0)


def test_a_flat_reference_yields_no_metrics_rather_than_a_nan_r2():
    assert cv.block_metrics(np.full(100, 10.0), np.full(100, 11.0)) == {}


def test_bootstrap_interval_contains_the_mean_and_widens_with_noise():
    tight = bootstrap_ci([10.0] * 6 + [10.1])
    wide = bootstrap_ci([1, 20, 3, 25, 7, 30, 12])
    assert tight[1] <= tight[0] <= tight[2] and wide[1] <= wide[0] <= wide[2]
    assert (wide[2] - wide[1]) > (tight[2] - tight[1])
    assert np.isnan(bootstrap_ci([])[0])


def test_paired_difference_detects_a_consistent_gap():
    a = [3.0, 3.2, 2.9, 3.1, 3.0, 3.3]
    b = [6.0, 6.1, 5.8, 6.3, 6.0, 6.2]
    mean, lo, hi = paired_diff_ci(a, b)
    assert hi < 0 and mean == pytest.approx(-3.0, abs=0.2)


def test_summarise_reports_the_unit_count():
    s = summarise([1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["mean"] == 2.0 and s["ci_low"] <= 2.0 <= s["ci_high"]


def test_cross_validation_ranks_the_methods_on_the_twin(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from setu import grid, twin
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    snap = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"
    monkeypatch.setenv("SETU_CACHE_DIR", str(snap))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    site = load_site("rajkot")
    hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
    nodes = grid.instrumented(grid.build_lattice(site))[:8]
    t = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
    out = cv.run(t, nodes, folds=4)
    m = out["methods"]
    assert set(m) == set(cv.METHODS) and out["folds"] >= 3
    # Correcting for humidity must beat doing nothing, on average over nodes.
    assert m["humidity"]["mae"]["mean"] < m["raw"]["mae"]["mean"]
    assert out["contrasts"]["boosted_minus_raw_mae"]["boosted_better"]
    assert 0.0 < m["boosted"]["coverage"]["mean"] <= 1.0


def test_every_contrast_names_its_unit_floor_and_corrected_p(monkeypatch):
    from pathlib import Path
    from setu import grid, twin
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    monkeypatch.setenv("SETU_CACHE_DIR", str(Path(__file__).resolve().parents[1] / "data/fixtures/upstream"))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    site = load_site("rajkot")
    hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
    nodes = grid.instrumented(grid.build_lattice(site))[:8]
    out = cv.run(twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig()), nodes, folds=4)
    for c in out["contrasts"].values():
        assert c["unit"] == "node" and c["holm_family"] == 3
        assert c["p_holm"] >= c["p"] >= c["p_floor"] > 0
