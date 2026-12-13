import numpy as np
import pytest

from setu.study import inference as inf


def test_the_exact_test_matches_hand_enumeration():
    # Two clusters: sign assignments (+,+),(+,-),(-,+),(-,-); |mean| = 1.5 only for the
    # two same-sign cases, so p = 2/4.
    t = inf.sign_flip_test([1.0, 2.0])
    assert t["method"] == "exact" and t["p"] == pytest.approx(0.5)
    assert t["floor"] == pytest.approx(0.5)


def test_p_cannot_fall_below_its_stated_floor():
    t = inf.sign_flip_test([3.0] * 10)
    assert t["method"] == "exact" and t["p"] == pytest.approx(2 / 2 ** 10)
    assert t["p"] >= t["floor"]
    mc = inf.sign_flip_test([3.0] * 30, draws=999)
    assert mc["method"] == "monte_carlo" and mc["p"] == pytest.approx(1 / 1000)
    assert mc["floor"] == pytest.approx(1 / 1000)       # never reported as zero


def test_a_null_effect_is_not_rejected_and_a_real_one_is():
    rng = np.random.default_rng(3)
    null = inf.sign_flip_test(rng.normal(0, 1, 14))
    real = inf.sign_flip_test(rng.normal(2.0, 0.5, 14))
    assert null["p"] > 0.05 > real["p"]


def test_monte_carlo_is_reproducible_for_a_seed_and_differs_across_seeds():
    d = list(np.random.default_rng(0).normal(0.3, 1, 30))
    a, b = inf.sign_flip_test(d, seed=1), inf.sign_flip_test(d, seed=1)
    assert a == b and inf.sign_flip_test(d, seed=2)["p"] != a["p"]


def test_too_few_clusters_gives_no_p_value_rather_than_a_guess():
    assert inf.sign_flip_test([1.0])["p"] is None
    assert inf.sign_flip_test([])["method"] == "none"
    assert inf.sign_flip_test([float("nan"), 1.0])["n"] == 1


def test_holm_matches_a_worked_example_and_is_monotone():
    # sorted p: .01,.02,.04 over m=3 -> .03, .04, .04 (monotone), alpha .05
    out = inf.holm({"a": 0.04, "b": 0.01, "c": 0.02})
    assert out["b"]["p_holm"] == pytest.approx(0.03)
    assert out["c"]["p_holm"] == pytest.approx(0.04)
    assert out["a"]["p_holm"] == pytest.approx(0.04)
    assert all(v["reject"] for v in out.values())
    out = inf.holm({"a": 0.04, "b": 0.03, "c": 0.9})
    # sorted .03,.04,.9 over m=3: 3*.03=.09, 2*.04=.08 -> raised to .09 to stay monotone
    assert out["b"]["p_holm"] == pytest.approx(0.09)
    assert out["a"]["p_holm"] == pytest.approx(0.09) and not out["a"]["reject"]


def test_holm_survival_changes_with_the_family_not_just_the_p():
    alone = inf.holm({"x": 0.03})
    in_family = inf.holm({"x": 0.03, "y": 0.2, "z": 0.5})
    assert alone["x"]["reject"] and not in_family["x"]["reject"]


def test_an_untestable_member_is_excluded_not_counted_as_a_non_rejection():
    out = inf.holm({"a": 0.03, "b": None})
    assert out["b"]["tested"] is False and out["a"]["p_holm"] == pytest.approx(0.03)


def test_design_effect_is_one_for_independent_data_and_large_for_clustered():
    rng = np.random.default_rng(5)
    clusters = np.repeat(np.arange(20), 25)
    indep = inf.design_effect(rng.normal(size=500), clusters)
    shared = rng.normal(size=20)[clusters] * 3 + rng.normal(size=500) * 0.3
    clustered = inf.design_effect(shared, clusters)
    assert indep["design_effect"] < 2.5      # sampling noise in the ICC, not structure
    assert clustered["design_effect"] > 10 and clustered["n_effective"] < 50
    assert clustered["clusters"] == 20


def test_contrast_family_reports_family_size_and_correction():
    rng = np.random.default_rng(1)
    fam = inf.contrast_family({
        "strong": list(rng.normal(2, .4, 14)), "weak": list(rng.normal(.25, 1, 14)),
        "none": list(rng.normal(0, 1, 14))})
    assert all(v["family_size"] == 3 for v in fam.values())
    assert fam["strong"]["reject_holm"] and not fam["none"]["reject_holm"]
    assert all(v["p_holm"] >= v["p"] for v in fam.values())
