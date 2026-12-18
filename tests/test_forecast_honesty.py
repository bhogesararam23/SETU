"""Forecast-honesty study (X013) reports bound fields."""

from setu.study import forecast_honesty


def test_forecast_honesty_reports_bound_fields(monkeypatch):
    fake_rows = [
        {"horizon_h": 1, "skill_vs_persistence": -0.02, "skill_vs_diurnal": 0.5,
         "interval_coverage": 0.78, "interval_width": 4.0, "model_rmse": 2.0,
         "n": 100, "diagnostics": {"nodes_scored": 4}},
        {"horizon_h": 3, "skill_vs_persistence": -0.05, "skill_vs_diurnal": 0.3,
         "interval_coverage": 0.80, "interval_width": 6.0, "model_rmse": 3.0,
         "n": 100},
        {"horizon_h": 6, "skill_vs_persistence": 0.01, "skill_vs_diurnal": 0.2,
         "interval_coverage": 0.82, "interval_width": 8.0, "model_rmse": 4.0,
         "n": 100},
    ]

    monkeypatch.setattr(forecast_honesty, "calibrate_all",
                        lambda *a, **k: ({"n1": object()}, {}, {}))
    monkeypatch.setattr(forecast_honesty, "forecast_all",
                        lambda *a, **k: fake_rows)

    out = forecast_honesty.run(object(), [object(), object()], threshold=15.0)
    assert out["H1_skill_vs_persistence_positive"]["within_bound"] is False
    assert out["H2_skill_vs_diurnal_positive"]["within_bound"] is True
    assert out["H3_coverage_near_nominal"]["within_bound"] is True
    assert out["method"]["diurnal_baseline"] == "hour_of_day"
    assert out["method"]["recent_fraction"] == 0.5
    assert out["horizons"]["1"]["skill_vs_persistence"] == -0.02
