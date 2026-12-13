"""How much of the response result depends on a choice, not on the data.

The response layer has numbers somebody picked: the action level, each lever's
half-life, and five gate settings. A result that flips when one of them moves
by a plausible amount is a property of the setting. This study moves them one
at a time around the shipped values (and the two that interact, action level
and posterior floor, jointly) on the same calibrated, attributed products, and
reports what changed:

* how many dispatches and suppressions the engine produces, and per node-day;
* which gate does the refusing (the ledger's `gate` field);
* for the half-life axis, the equal-cost gain of triggering over a fixed
  roster - the one comparison that justifies triggering at all - because the
  dose interval is the only place the half-life enters.

Nothing is tuned here. The shipped value is marked in every table so a reader
can see how far it sits from the cliff, if there is one.
"""

from __future__ import annotations

import dataclasses
from typing import Mapping, Sequence

from ..config import ActionTable, Gates, Lever, load_action_table
from ..pipeline import NodeProduct, _coarse_breach_hours, run_response
from ..respond import roster_vs_triggered

ACTION_LEVELS = (10.0, 15.0, 20.0, 25.0, 35.0, 60.0)
HALF_LIFE_SCALES = (0.5, 1.0, 2.0)
POSTERIOR_FLOORS = (0.35, 0.45, 0.60, 0.75)
PERSISTENCE = ((1, 1), (2, 3), (3, 4), (3, 6))
DWELL_MINUTES = (30.0, 60.0, 90.0, 180.0, 360.0)


def with_gates(table: ActionTable, **changes) -> ActionTable:
    return dataclasses.replace(table, gates=dataclasses.replace(table.gates, **changes))


def with_half_life_scale(table: ActionTable, scale: float) -> ActionTable:
    levers: dict[str, Lever] = {
        k: dataclasses.replace(
            v, half_life_min=None if v.half_life_min is None else v.half_life_min * scale)
        for k, v in table.levers.items()}
    return dataclasses.replace(table, levers=levers)


def _row(label: str, value, shipped: bool, summary: Mapping, node_days: float
         ) -> dict[str, object]:
    actions = int(summary["actions"])
    return {"setting": label, "value": value, "shipped": shipped,
            "dispatches": actions, "suppressed": int(summary["suppressed"]),
            "dispatches_per_node_day": round(actions / max(node_days, 1e-9), 4),
            "by_gate": dict(summary.get("suppressed_by_gate", {})),
            "by_lever": dict(summary.get("actions_by_lever", {}))}


def run(products: Mapping[str, NodeProduct], base_threshold: float,
        coarse_level: float, *, table: ActionTable | None = None
        ) -> dict[str, object]:
    table = table or load_action_table()
    any_p = next(iter(products.values()))
    hours = len(any_p.calibrated)
    node_days = len(products) * hours / 24.0

    def go(tab: ActionTable, threshold: float) -> Mapping:
        summary, _ = run_response(products, threshold, per_kind=0, table=tab)
        return summary

    out: dict[str, object] = {"nodes": len(products), "hours": hours,
                              "base_threshold_ugm3": base_threshold, "axes": {}}
    g = table.gates

    out["axes"]["action_level_ugm3"] = [
        _row("action level", lvl, lvl == base_threshold,
             go(table, lvl), node_days) for lvl in ACTION_LEVELS]
    out["axes"]["min_source_posterior"] = [
        _row("posterior floor", f, f == g.min_source_posterior,
             go(with_gates(table, min_source_posterior=f), base_threshold), node_days)
        for f in POSTERIOR_FLOORS]
    out["axes"]["persistence_k_of_n"] = [
        _row("persistence", f"{k} of {n}",
             (k, n) == (g.persistence_windows, g.persistence_of),
             go(with_gates(table, persistence_windows=k, persistence_of=n),
                base_threshold), node_days) for k, n in PERSISTENCE]
    out["axes"]["min_dwell_minutes"] = [
        _row("dwell", d, d == g.min_dwell_minutes,
             go(with_gates(table, min_dwell_minutes=d), base_threshold), node_days)
        for d in DWELL_MINUTES]
    out["axes"]["interval_excludes_threshold"] = [
        _row("uncertainty gate", on, on == g.uncertainty_must_exclude_threshold,
             go(with_gates(table, uncertainty_must_exclude_threshold=on),
                base_threshold), node_days) for on in (True, False)]

    # The interacting pair: a loose floor only matters at a level that arms.
    grid_rows = []
    for lvl in ACTION_LEVELS:
        for f in POSTERIOR_FLOORS:
            s = go(with_gates(table, min_source_posterior=f), lvl)
            grid_rows.append({"action_level": lvl, "posterior_floor": f,
                              "dispatches": int(s["actions"])})
    out["grid_level_by_floor"] = grid_rows

    # Half-life enters through the dose interval, so it is scored where it acts:
    # the equal-cost coverage of triggered versus rostered passes.
    breach = _coarse_breach_hours(products, coarse_level)
    half = []
    for scale in HALF_LIFE_SCALES:
        scaled = with_half_life_scale(table, scale)
        row = {"scale": scale, "shipped": scale == 1.0, "levers": {}}
        for key, lever in scaled.levers.items():
            if lever.half_life_min is None or not breach:
                continue
            c = roster_vs_triggered(breach, 2, lever.half_life_min)
            row["levers"][key] = {"half_life_min": round(lever.half_life_min, 1),
                                  "gain": round(c["gain"], 3),
                                  "roster": round(c["roster_coverage"], 3),
                                  "triggered": round(c["triggered_coverage"], 3)}
        half.append(row)
    out["axes"]["half_life_scale"] = half
    out["breach_hours"] = len(set(breach))

    out["findings"] = _findings(out)
    return out


def _findings(out: Mapping) -> list[str]:
    """Plain statements a reader can check against the tables."""
    notes: list[str] = []
    levels = out["axes"]["action_level_ugm3"]
    counts = [r["dispatches"] for r in levels]
    if counts and counts[-1] == 0 and counts[0] > 0:
        first_zero = next(r["value"] for r in levels if r["dispatches"] == 0)
        notes.append(
            f"The engine goes silent at an action level of {first_zero:g} "
            "ug/m3 and above: the result is a property of the level chosen, "
            "not of the grid.")
    floors = out["axes"]["min_source_posterior"]
    spread = max(r["dispatches"] for r in floors) - min(r["dispatches"] for r in floors)
    base = next((r["dispatches"] for r in floors if r["shipped"]), 0) or 1
    notes.append(f"Moving the posterior floor across {floors[0]['value']:g}-"
                 f"{floors[-1]['value']:g} changes dispatches by {spread} "
                 f"({spread / base:.0%} of the shipped count).")
    for axis, why in (
            ("min_source_posterior",
             "the attribution step has already abstained below its own 0.45 floor, "
             "so a looser response floor has nothing left to admit"),
            ("min_dwell_minutes",
             "observations arrive hourly, so a dwell shorter than the cadence can "
             "never bind")):
        rows = out["axes"][axis]
        for a, b in zip(rows, rows[1:]):
            if a["dispatches"] == b["dispatches"]:
                notes.append(
                    f"{axis.replace('_', ' ')} {a['value']:g} and {b['value']:g} give "
                    f"identical results: {why}.")
    for row in out["axes"]["half_life_scale"]:
        gains = [v["gain"] for v in row["levers"].values()]
        if gains and row["scale"] != 1.0:
            notes.append(f"With half-lives x{row['scale']:g}, the triggered-versus-"
                         f"roster gain ranges {min(gains):+.2f} to {max(gains):+.2f}.")
    return notes
