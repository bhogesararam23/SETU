from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from setu.study import attribution_ablation as ab

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


def test_the_rule_baseline_finds_the_threshold_that_separates_a_clean_case():
    rng = np.random.default_rng(0)
    ratio = pd.Series(np.r_[rng.uniform(0.6, 0.9, 200), rng.uniform(0.05, 0.4, 200)])
    truth = pd.Series(["road_dust"] * 200 + ["secondary"] * 200)
    rule = ab.tune_threshold_rule(ratio, truth, ["road_dust", "secondary"])
    assert 0.4 <= rule["threshold"] <= 0.6
    assert rule["train_accuracy"] == pytest.approx(1.0)
    assert rule["fallback"] == "secondary"


def test_zeroing_a_group_leaves_the_others_alone():
    df = pd.DataFrame({"coarse_ratio": [0.5], "co_excess": [3.0]})
    out = ab._zero(df, ["coarse_ratio"])
    assert out["coarse_ratio"].iloc[0] == 0.0 and out["co_excess"].iloc[0] == 3.0
    assert df["coarse_ratio"].iloc[0] == 0.5            # the input is not mutated


def test_every_feature_belongs_to_exactly_one_group_or_the_network_channel():
    from setu.attribute.classifier import ATTR_FEATURES
    grouped = [c for cols in ab.GROUPS.values() for c in cols]
    assert len(grouped) == len(set(grouped))
    assert set(ATTR_FEATURES) - set(grouped) == {"upwind_coarse_ratio"}


def test_the_classifier_beats_chance_and_the_blind_unit_on_the_twin(monkeypatch):
    from setu import grid, twin
    from setu.config import load_site
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAP))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    site = load_site("rajkot")
    hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
    nodes = grid.instrumented(grid.build_lattice(site))[:10]
    t = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
    out = ab.run(t, nodes)
    v = out["variants"]
    assert v["full"]["accuracy"] > out["chance"] + 0.1
    assert v["full"]["accuracy"] >= v["majority_class"]["accuracy"]
    # The claim the project rests on: size-fraction channels are worth having.
    assert out["contrasts"]["full_minus_without_size_fraction"]["accuracy_gain"] > 0
    assert set(v) >= {"full", "without_gases", "without_weather", "majority_class",
                      "fixed_threshold_rule", "size_fraction_only"}
