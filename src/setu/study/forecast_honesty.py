"""Diurnal baseline and recalibrated conformal coverage (X013).

Scores the walk-forward forecast after the registered honesty changes:
hour-of-day diurnal climatology as the skill_vs_diurnal baseline, and
recent-half split conformal bands. Skill against persistence is reported as
measured; it is not tuned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .. import grid, twin
from ..pipeline import calibrate_all, forecast_all

NOMINAL_COVERAGE = 0.80
COVERAGE_TOLERANCE = 0.05
HORIZONS = (1, 3, 6)


def _by_horizon(rows: Sequence[Mapping[str, object]]) -> dict[int, dict[str, object]]:
    out: dict[int, dict[str, object]] = {}
    for row in rows:
        h = int(row["horizon_h"])
        out[h] = dict(row)
    return out


def run(t: twin.DigitalTwin, nodes: Sequence[grid.Node], *,
        threshold: float = 15.0) -> dict[str, object]:
    products, _, _ = calibrate_all(t, list(nodes), threshold)
    rows = forecast_all(products, list(nodes))
    by_h = _by_horizon(rows)

    skills_p = {h: float(by_h[h]["skill_vs_persistence"]) for h in HORIZONS if h in by_h}
    skills_d = {h: float(by_h[h]["skill_vs_diurnal"]) for h in HORIZONS if h in by_h}
    covers = {h: float(by_h[h]["interval_coverage"]) for h in HORIZONS if h in by_h
              if by_h[h].get("interval_coverage") is not None}

    lo = NOMINAL_COVERAGE - COVERAGE_TOLERANCE
    hi = NOMINAL_COVERAGE + COVERAGE_TOLERANCE
    h1_ok = bool(skills_p) and all(v > 0 for v in skills_p.values())
    h2_ok = bool(skills_d) and all(v > 0 for v in skills_d.values())
    h3_ok = bool(covers) and all(lo <= v <= hi for v in covers.values())

    return {
        "method": {
            "diurnal_baseline": "hour_of_day",
            "conformal": "split_recent_half",
            "recent_fraction": 0.5,
            "alpha": 0.20,
            "nominal_coverage": NOMINAL_COVERAGE,
        },
        "horizons": {
            str(h): {
                "skill_vs_persistence": round(skills_p[h], 4) if h in skills_p else None,
                "skill_vs_diurnal": round(skills_d[h], 4) if h in skills_d else None,
                "interval_coverage": round(covers[h], 4) if h in covers else None,
                "interval_width": (round(float(by_h[h]["interval_width"]), 4)
                                   if h in by_h and by_h[h].get("interval_width") is not None
                                   else None),
                "model_rmse": (round(float(by_h[h]["model_rmse"]), 4)
                               if h in by_h else None),
                "n": int(by_h[h]["n"]) if h in by_h else None,
            }
            for h in HORIZONS
        },
        "H1_skill_vs_persistence_positive": {
            "skills": {str(k): round(v, 4) for k, v in skills_p.items()},
            "within_bound": h1_ok,
        },
        "H2_skill_vs_diurnal_positive": {
            "skills": {str(k): round(v, 4) for k, v in skills_d.items()},
            "within_bound": h2_ok,
        },
        "H3_coverage_near_nominal": {
            "coverages": {str(k): round(v, 4) for k, v in covers.items()},
            "band": [lo, hi],
            "within_bound": h3_ok,
        },
        "nodes": len(products),
        "diagnostics": next((r.get("diagnostics") for r in rows if r.get("diagnostics")),
                            {}),
    }
