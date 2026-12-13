"""Which conclusions survive the twin being wrong about the sensor?

Everything in this repository is validated against a twin whose sensor model we
wrote, then scored by the same model. The humidity correction assumes an
exponent b = 0.20; the twin's calibration spread assumes particular gains and
offsets. If the twin is perturbed while the pipeline keeps its assumptions, the
conclusions that move are properties of the simulator, and the ones that stay
are not.

One parameter is changed at a time (see experiments/X006). For each setting and
seed the study records the calibration error of four corrections, the
classifier's accuracy and the response layer's dispatch count. Intervals are over
seeds and, with a handful of seeds, coarse.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .. import grid, pipeline, twin
from ..config import load_action_table
from . import attribution_ablation, calibration_cv
from .stats import summarise

#: parameter -> values tried; the middle value is the twin's default.
GRID: dict[str, tuple[float, ...]] = {
    "hygroscopic_b": (0.10, 0.20, 0.30),
    "gain_spread": (0.05, 0.10, 0.20),
    "offset_spread": (0.75, 1.5, 3.0),
    "drift_fraction": (0.0, 0.25, 0.5),
}
DEFAULTS = {k: v[1] for k, v in GRID.items()}


def settings() -> list[tuple[str, float | None]]:
    """The base case once, then every non-default value of every parameter."""
    out: list[tuple[str, float | None]] = [("base", None)]
    for name, values in GRID.items():
        out.extend((name, v) for v in values if v != DEFAULTS[name])
    return out


def one_run(site, hourly, nodes, overrides: Mapping[str, float], seed: int,
            *, folds: int = 3, threshold: float = 15.0) -> dict[str, float]:
    cfg = twin.TwinConfig(seed=seed, **overrides)
    t = twin.DigitalTwin(hourly, nodes, site, cfg)
    cv = calibration_cv.run(t, nodes, folds=folds, threshold=threshold)
    att = attribution_ablation.run(t, nodes)
    products, _, _ = pipeline.calibrate_all(t, nodes, threshold)
    table = load_action_table()
    pipeline.attribute_all(products, nodes, table.gates.min_source_posterior)
    resp, _ = pipeline.run_response(products, threshold, per_kind=0, table=table)
    row = {f"mae_{m}": cv["methods"][m]["mae"]["mean"]
           for m in calibration_cv.METHODS if m in cv["methods"]}
    row["attribution_accuracy"] = att["variants"]["full"]["accuracy"]
    row["dispatches"] = float(resp["actions"])
    return row


def run(site, hourly, *, nodes: int = 8, seeds: Sequence[int] = (20261010, 7, 19),
        folds: int = 3, threshold: float = 15.0, log=print) -> dict[str, object]:
    lattice = grid.instrumented(grid.build_lattice(site))[:nodes]
    table: list[dict[str, object]] = []
    for name, value in settings():
        overrides = {} if name == "base" else {name: value}
        runs = []
        for seed in seeds:
            log(f"[study]   {name}={value if value is not None else 'default'} seed {seed}")
            runs.append(one_run(site, hourly, lattice, overrides, seed,
                                folds=folds, threshold=threshold))
        metrics = {m: summarise([r[m] for r in runs if m in r]) for m in runs[0]}
        order = [m for m in ("raw", "humidity", "linear", "boosted")
                 if f"mae_{m}" in metrics]
        by_mean = sorted(order, key=lambda m: -metrics[f"mae_{m}"]["mean"])
        table.append({"parameter": name, "value": value, "metrics": metrics,
                      "mae_ordering_worst_to_best": by_mean,
                      "seeds": [int(s) for s in seeds]})
    base = next(r for r in table if r["parameter"] == "base")["metrics"]

    def rel(m: str, row: Mapping) -> float:
        b = base[m]["mean"]
        return (row["metrics"][m]["mean"] - b) / b if b else float("nan")

    for row in table:
        row["relative_to_base"] = {m: round(rel(m, row), 4) for m in row["metrics"]}
    expected = ["raw", "humidity", "linear", "boosted"]
    return {"nodes": nodes, "seeds": [int(s) for s in seeds], "grid": {
                k: list(v) for k, v in GRID.items()},
            "settings": table, "expected_ordering": expected,
            "ordering_holds_everywhere": all(
                r["mae_ordering_worst_to_best"] == expected for r in table),
            "note": "The twin's parameters were perturbed; the pipeline's "
                    "assumptions (b = 0.20 in the humidity correction) were not."}
