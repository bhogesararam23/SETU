"""Unit coverage for X011 drift-monitor scoring helpers."""

import numpy as np
import pandas as pd

from setu.study import drift_monitor


def test_score_separates_drifting_and_clean_nodes():
    idx = pd.date_range("2026-09-01", periods=400, freq="h")
    clean = pd.Series(np.zeros(400), index=idx)
    drift = pd.Series(np.concatenate([np.zeros(50), np.full(350, 20.0)]), index=idx)
    out = drift_monitor._score(
        {"clean": clean, "drift": drift},
        {"clean": False, "drift": True},
        allowance=0.5, interval=5.0, warm_up=24, cooldown=24, min_alarms=1)
    assert out["tp"] == 1
    assert out["tn"] == 1
    assert out["sensitivity"] == 1.0
    assert out["specificity"] == 1.0
    assert out["ttd_hours_mean"] is not None


def test_select_prefers_a_setting_that_meets_h1():
    rows = [
        {"sensitivity_mean": 0.5, "specificity_mean": 0.5, "name": "weak"},
        {"sensitivity_mean": 0.8, "specificity_mean": 0.95, "name": "good"},
        {"sensitivity_mean": 0.9, "specificity_mean": 0.5, "name": "sens_only"},
    ]
    assert drift_monitor._select(rows)["name"] == "good"


def test_synthetic_clean_does_not_quarantine_gaussian_noise():
    setting = {"allowance": 1.0, "interval": 15.0, "warm_up": 168,
               "cooldown": 168, "min_alarms": 2}
    out = drift_monitor._synthetic_clean_ok(setting, hours=400, seeds=(1, 2, 3))
    assert out["quarantined"] == 0
    assert out["within_bound"] is True
