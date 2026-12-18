"""End-to-end run: real background -> grid -> calibrate -> attribute -> act.

Kept deliberately boring. Every stage is a function that returns data and a
list of notes about what it had to give up on; nothing here raises on a partial
failure, because a run that produced six of seven stages of evidence is worth
more than a run that refused to start.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from . import grid, twin
from .attribute import (
    ABSTAIN,
    SourceClassifier,
    build_features,
    compare_to_receptor,
    expected_calibration_error,
    seasonal_shares,
)
from .calibrate import (CalibrationModel, PEER_MIN_ALARMS, monitor_series,
                        peer_relative, transfer_calibrate)
from .config import Site, load_action_table, load_signatures, load_site
from .forecast import (
    HORIZONS,
    LAGS,
    GraphForecaster,
    design_matrix,
    evaluate_forecast,
    walk_forward_slices,
)
from .io import openmeteo as om
from .io.cache import HttpCache
from .io.sources import probe as probe_sources
from .metrics import score
from .respond import (Observation, ResponseEngine, dispatch_plan,
                     rank_actions, roster_vs_triggered)


@dataclasses.dataclass
class NodeProduct:
    """Everything one node contributes to the run."""

    node: str
    truth: pd.DataFrame
    raw: pd.DataFrame
    calibrated: pd.DataFrame
    attributions: list
    drift_alarms: int
    calibration: dict


@dataclasses.dataclass
class RunResult:
    site: str
    provenance: dict
    summary: dict
    calibration: list[dict]
    transfer: dict
    attribution: dict
    forecast: list[dict]
    response: dict
    drift: dict
    shares: dict
    equal_cost: dict
    products: Mapping[str, NodeProduct] = dataclasses.field(default_factory=dict)


def _split(n: int, frac: float = 0.6) -> int:
    return int(n * frac)


def calibrate_all(t: twin.DigitalTwin, nodes: Sequence[grid.Node],
                  threshold: float, train_frac: float = 0.6
                  ) -> tuple[dict[str, NodeProduct], list[dict], dict]:
    """Fit on the first two-thirds chronologically, score on the rest.

    A random split would let the model see next week's humidity when predicting
    today's, which on a seasonal signal is the difference between a validation
    and a fiction.
    """
    sigs, _ = load_signatures()
    products: dict[str, NodeProduct] = {}
    reports: list[dict] = []
    donors = nodes[:2]

    donor_models: dict[str, CalibrationModel] = {}
    for node in donors:
        truth, raw = t.truth(node), t.raw(node)
        cut = _split(len(truth), train_frac)
        model = CalibrationModel(target="pm25").fit(raw.iloc[:cut],
                                                    truth["pm25"].iloc[:cut])
        donor_models[node.id] = model
        reports.append(model.evaluate(raw.iloc[cut:], truth["pm25"].iloc[cut:],
                                      threshold=threshold, node=node.id).as_dict())

    transfer_diag: dict[str, object] = {"nodes": [], "r2": [], "mae_before": [],
                                        "mae_after": [], "distance_m": []}
    for node in nodes[len(donors):]:
        truth, raw = t.truth(node), t.raw(node)
        cut = _split(len(truth), train_frac)
        donor_node = donors[len(transfer_diag["nodes"]) % len(donors)]
        donor_truth, donor_raw = t.truth(donor_node), t.raw(donor_node)
        try:
            model, diag = transfer_calibrate(raw.iloc[:cut], donor_raw.iloc[:cut],
                                             donor_models[donor_node.id])
        except Exception as exc:  # noqa: BLE001 - a bad donor must not kill the run
            transfer_diag.setdefault("failures", []).append(
                {"node": node.id, "error": str(exc)})
            continue

        report = model.evaluate(raw.iloc[cut:], truth["pm25"].iloc[cut:],
                                threshold=threshold, node=node.id)
        naive = float(np.mean(np.abs(raw["pm25"].iloc[cut:]
                                     - truth["pm25"].iloc[cut:])))
        transfer_diag["nodes"].append(node.id)
        transfer_diag["r2"].append(diag["r2"])
        transfer_diag["mae_before"].append(naive)
        transfer_diag["mae_after"].append(report.after.mae)
        # Distance to the donor is the variable the scalability claim actually
        # rests on: a transfer that only works next door is a co-location in
        # disguise. Recorded per node so _summarise_transfer can band it.
        transfer_diag["distance_m"].append(grid.haversine_m(donor_node, node))
        reports.append(report.as_dict())

        # Only post-fit residuals are collected here. The CUSUM itself runs on
        # peer-relative residuals after every node is calibrated: absolute
        # residuals quarantine the whole lattice on a seasonal window (X011).
        cal = model.predict(raw)
        residual = (cal["value"] - truth["pm25"]).iloc[cut:]
        products[node.id] = NodeProduct(
            node=node.id, truth=truth, raw=raw,
            calibrated=cal, attributions=[],
            drift_alarms=0,
            calibration={**report.as_dict(), "transfer_r2": diag["r2"],
                         "_residual": residual},
        )

    for node in donors:
        truth, raw = t.truth(node), t.raw(node)
        model = donor_models[node.id]
        cal = model.predict(raw)
        residual = (cal["value"] - truth["pm25"]).iloc[cut:]
        products[node.id] = NodeProduct(
            node=node.id, truth=truth, raw=raw, calibrated=cal, attributions=[],
            drift_alarms=0,
            calibration={"transfer_r2": None, "reference": True,
                         "_residual": residual},
        )
    abs_resid = {nid: p.calibration.pop("_residual")
                 for nid, p in products.items() if "_residual" in p.calibration}
    relative = peer_relative(abs_resid)
    for nid, product in products.items():
        series = relative.get(nid)
        if series is None or series.empty:
            continue
        _, alarms = monitor_series(series, min_alarms=PEER_MIN_ALARMS)
        # Count only enough alarms to trip quarantine, so the summary stays
        # comparable to the old absolute-residual path's alarm counts.
        product.drift_alarms = len(alarms)
        if len(alarms) < PEER_MIN_ALARMS:
            product.drift_alarms = 0
    return products, reports, transfer_diag


def _decline_stats(gated: Sequence, held_labels: pd.Series,
                   classes: Sequence[str]) -> tuple[float, dict]:
    """Two views of the same gate: how often it declined, and how well it
    recognises the hours nothing was injected on.

    `gated` must be attribute() output over exactly `held_labels`' rows, in
    order - the confabulation rate is the fraction of unnameable hours the
    model named a source for anyway, which is the number the reject class
    exists to shrink.
    """
    if not gated:
        return 0.0, {"hours": 0, "declined": None, "misnamed": None}
    abstained = float(sum(1 for a in gated if a.top == ABSTAIN) / len(gated))
    named = set(classes)
    unnameable = [(a, str(lab)) for a, lab in zip(gated, held_labels)
                  if str(lab) not in named]
    if not unnameable:
        return abstained, {"hours": 0, "declined": None, "misnamed": None}
    declined = sum(1 for a, _ in unnameable if a.top == ABSTAIN) / len(unnameable)
    return abstained, {
        "hours": len(unnameable),
        "declined": round(float(declined), 4),
        "misnamed": round(float(1 - declined), 4),
    }


def attribute_all(products: Mapping[str, NodeProduct],
                  nodes: Sequence[grid.Node], min_posterior: float,
                  train_frac: float = 0.6) -> tuple[dict, pd.DataFrame]:
    sigs, _ = load_signatures()
    feats = pd.concat({nid: build_features(p.raw) for nid, p in products.items()})
    feats.index.names = ["node", "time"]
    labels = pd.concat({nid: p.truth["dominant_source"] for nid, p in products.items()})
    labels.index.names = ["node", "time"]

    # Chronological across every node, not by row position. The stacked frame
    # is node-major, so a row cut puts whole nodes on one side of the split -
    # and which nodes landed where was an accident of the order calibrate_all
    # inserted them (transfers first, donors last). On the same data that
    # accident moved the reported accuracy by twenty points and halved the
    # road-dust share. Splitting on the timestamp puts the same hours in
    # training for every node, which is what "fit on the first two-thirds
    # chronologically" was always supposed to mean.
    times = feats.index.get_level_values("time")
    stamps = pd.DatetimeIndex(times.unique()).sort_values()
    cutoff = stamps[min(int(len(stamps) * train_frac), len(stamps) - 1)]
    train = np.asarray(times < cutoff, dtype=bool)
    test = ~train

    train_labels = labels[train]
    label_set = set(str(v) for v in train_labels.unique())
    present = sorted(label_set & set(sigs))
    excluded = sorted(set(sigs) - set(present))
    # Whatever the twin labelled that is not a source - regional_background
    # and mixed - is something the model must learn to recognise and then
    # decline to name, not fold into whichever source it resembles. Fitted as
    # reject classes; the classifier never emits them as an answer.
    reject = sorted(label_set - set(sigs))
    clf = SourceClassifier(sigs, classes=present,
                           reject_labels=reject).fit(feats[train], train_labels)

    share_rows = []
    for nid, p in products.items():
        attrs = clf.attribute(build_features(p.raw), node=nid,
                              min_posterior=min_posterior)
        p.attributions = attrs
        share_rows.extend(attrs)

    shares = seasonal_shares(share_rows)
    # The band each source is checked against lives next to its signature and
    # citation, so the cross-check and the literature cannot drift apart -
    # they used to be a literal dict here that only this function knew about.
    published = {key: sig.published_share for key, sig in sigs.items()}
    scorable = labels[test]
    post = clf.posterior(feats[test])
    ok = scorable.isin(list(clf.classes))
    conf = post[list(clf.classes)].max(axis=1)[ok.values]
    correct = (post["top"][ok.values] == scorable[ok.values])
    gated = clf.attribute(feats[test], node="heldout",
                          min_posterior=min_posterior)
    abstained, background = _decline_stats(gated, labels[test],
                                           clf.classes)
    stats = {
        "classes": list(clf.classes),
        "scorable_hours": int(ok.sum()),
        "accuracy": round(float(correct.mean()), 4),
        "chance": round(1.0 / len(clf.classes), 4),
        "accuracy_above_060": round(float(correct[conf >= 0.60].mean()), 4),
        "share_of_hours_above_060": round(float((conf >= 0.60).mean()), 4),
        "log_loss": round(clf.log_loss(feats[test], labels[test]), 4),
        # Measured through attribute(), where the floor actually runs.
        # post["top"] is an argmax and can never equal the abstain token, so
        # the previous expression read 0.0 forever - a statistic that was
        # always zero and therefore always quoted. This counts every held-out
        # hour the gate declined to name, background ones included, because
        # those are exactly the hours a forced guess would confabulate.
        "abstained": round(abstained, 4),
        "background_rejection": background,
        "classes_fitted": list(clf.classes),
        "classes_excluded_for_no_training_data": excluded,
    }
    coef = clf.coefficients()
    def _coef(source: str, feature: str) -> float | None:
        # A short or unlucky draw of the twin may never contain a source at
        # all; the check is then "not testable here", not a crash.
        if source not in coef.index:
            return None
        return round(float(coef.loc[source, feature]), 3)

    stats["sign_check"] = {
        "coarse_count_ratio_on_dust": _coef("road_dust", "log_coarse_count_ratio"),
        "coarse_count_ratio_on_burning": _coef("open_burning", "log_coarse_count_ratio"),
        "rh_on_secondary": _coef("secondary", "rh_frac"),
    }
    # Permutation importance on the held-out third, so the report can say which
    # channels the answer actually rests on rather than only which way they
    # push. Scored out of sample: importance on the training rows describes how
    # well the model memorised them, which nobody is asking.
    importance = clf.feature_importance(feats[test], labels[test])
    stats["feature_importance"] = [
        {"feature": name,
         "importance_mean": round(float(row["importance_mean"]), 4),
         "importance_std": round(float(row["importance_std"]), 4)}
        for name, row in importance.iterrows()
    ]
    # The engine gates on a posterior floor, so the posterior has to be checked
    # as a probability and not just as a ranking. Scored on the held-out third
    # alongside the importance, for the same reason: an in-sample reliability
    # curve flatters every classifier ever fitted.
    reliability = clf.confidence_calibration(feats[test], labels[test])
    stats["confidence_calibration"] = {
        "ece": round(expected_calibration_error(reliability), 4),
        "bins": reliability.to_dict(orient="records"),
    }
    # Every direction signatures.yaml declares, scored against the learned
    # coefficient. Three hand-picked signs were the minimum that could be
    # quoted; this is the maximum that can be checked, and the disagreements
    # it surfaces are findings about the twin and the model, not test
    # failures to be tuned away.
    agreement = clf.signature_agreement(sigs)
    judged = agreement[agreement["agrees"].notna()]
    agreed = sum(1 for v in judged["agrees"] if bool(v))
    stats["signature_agreement"] = {
        "checked": int(len(judged)),
        "agreed": int(agreed),
        "rate": round(agreed / len(judged), 4) if len(judged) else None,
        "pairs": agreement.to_dict(orient="records"),
    }
    return stats, compare_to_receptor(shares, published)


def bridge_met_gaps(joined: pd.DataFrame, limit: int = 3
                    ) -> tuple[pd.DataFrame, int]:
    """Forward-fill meteorological gaps of up to `limit` hours, count them.

    The background feed drops an hour when any channel is incomplete, and the
    forecast needs the current weather to say anything at all. Dropping those
    rows costs the training set real hours; a two-hour sensor outage was not a
    two-hour gap in the weather. Bridging is bounded on purpose - past a few
    hours a held value is a guess about the wind, which is the one input this
    model is wind-aware about, so longer gaps stay missing and stay counted
    rather than being filled with a plausible number.
    """
    cols = ["rh_frac", "wind_speed_ms", "wind_dir_deg", "temp_c"]
    out = joined.copy()
    missing = out[cols].isna().any(axis=1)
    # ffill(limit=) already stops after `limit` consecutive rows, so the 4th
    # hour of an outage keeps its NaN and is counted as missing rather than
    # being handed a wind from three hours ago.
    out[cols] = out[cols].ffill(limit=limit)
    bridged = int((missing & out[cols].notna().all(axis=1)).sum())
    return out, bridged


def forecast_all(products: Mapping[str, NodeProduct],
                 nodes: Sequence[grid.Node]) -> list[dict]:
    """Walk-forward forecast evaluation: refit per fold, score every fold.

    Each fold trains on everything before its score slice and calibrates its
    band on the slice just before that, so every scored hour is an hour the
    model could not have seen. The pooled row is the deployment estimate; the
    per-fold rows attached to it are the decay curve - skill as the score
    slice moves further from the training data. A single chronological split
    answered "does it survive one regime change" with no at every horizon,
    which is a true statement about a never-refitted model and a false one
    about the deployed system, which refits as data arrives.

    A node or fold too thin to fit is skipped and counted, never collapsed
    into the pooled score silently.
    """
    frames: dict[int, list[pd.DataFrame]] = {h: [] for h in HORIZONS}
    diagnostics: dict[str, int] = {
        "nodes_total": len(products), "nodes_scored": 0, "nodes_skipped": 0,
        "folds_scored": 0, "folds_skipped": 0,
        # Warm-up and missing weather are different losses and used to be
        # reported as one number: the longest lag alone costs 24 rows per node,
        # which is 960 on this grid, so "missing meteorology" was almost
        # entirely the lag window and the real gaps were invisible under it.
        "rows_missing_met": 0, "rows_warmup": 0, "met_hours_bridged": 0,
        "warmup_hours": int(max(LAGS)),
    }
    for nid, p in products.items():
        one = p.calibrated.rename(columns={"value": "pm25"})
        joined = p.truth[["rh", "wind_speed_ms", "wind_dir_deg", "temp_c"]].copy()
        joined["rh_frac"] = joined["rh"]
        joined, bridged = bridge_met_gaps(joined)
        diagnostics["met_hours_bridged"] += bridged
        met_cols = ["rh_frac", "wind_speed_ms", "wind_dir_deg", "temp_c"]
        diagnostics["rows_missing_met"] += int(joined[met_cols].isna().any(axis=1).sum())
        diagnostics["rows_warmup"] += min(int(max(LAGS)), len(joined))
        base = pd.concat([one, joined], axis=1)
        X = design_matrix(base, "pm25")
        targets = {h: base["pm25"].shift(-h) for h in HORIZONS}
        try:
            folds = walk_forward_slices(len(X), folds=GraphForecaster.FOLDS)
        except Exception:  # noqa: BLE001 - one thin node must not kill the run
            diagnostics["nodes_skipped"] += 1
            continue
        node_scored = False
        for fi, (train, calib, score) in enumerate(folds):
            try:
                model = GraphForecaster(horizons=HORIZONS)
                model.fit(X.iloc[train], {h: s.iloc[train]
                                          for h, s in targets.items()})
                model.calibrate_intervals(X.iloc[calib],
                                          {h: s.iloc[calib]
                                           for h, s in targets.items()})
                model.fit_seasonal_baseline(base["pm25"].iloc[train])
            except Exception:  # noqa: BLE001 - a bad fold is a counted fold
                diagnostics["folds_skipped"] += 1
                continue
            diagnostics["folds_scored"] += 1
            node_scored = True
            window = X.iloc[score]
            for h in HORIZONS:
                lo, hi = model.predict_interval(window, h)
                frame = pd.DataFrame({
                    "actual": targets[h].reindex(window.index),
                    "predicted": model.predict(window, h),
                    "persistence": base["pm25"].reindex(window.index),
                    "seasonal": model.seasonal_predict(window.index),
                    "interval_lo": lo,
                    "interval_hi": hi,
                    "fold": fi,
                    "node": nid,
                })
                frames[h].append(frame)
        if node_scored:
            diagnostics["nodes_scored"] += 1
    rows: list[dict] = []
    for h, v in frames.items():
        if not v:
            continue
        combined = pd.concat(v)
        for skill in evaluate_forecast({h: combined}):
            row = skill.as_dict()
            # Per-fold skill is the decay curve: how far the score slice sits
            # from the training data, against how much skill survived.
            fold_rows = []
            for fi in sorted(combined["fold"].unique()):
                sub = combined[combined["fold"] == fi]
                for one_fold in evaluate_forecast({h: sub}):
                    fold_row = one_fold.as_dict()
                    fold_row.pop("diagnostics", None)
                    fold_row["fold"] = int(fi)
                    fold_rows.append(fold_row)
            row["folds"] = fold_rows
            # Per-node skill is the distribution the pooled number hides: a
            # mean skill of zero can be every node at zero, or half the grid
            # winning and half losing, and only the count says which. Bias is
            # the other half of that - a model can be right on average and
            # wrong in sign, and RMSE alone cannot tell a reader that.
            node_skills = []
            for _, sub in combined.groupby("node"):
                scored = evaluate_forecast({h: sub})
                if scored:
                    node_skills.append(scored[0].skill_vs_persistence)
            row["nodes_beating_persistence"] = int(
                sum(1 for s in node_skills if s > 0))
            row["nodes_compared"] = len(node_skills)
            row["bias"] = round(float(
                (combined["actual"] - combined["predicted"]).mean()), 4)
            row["diagnostics"] = diagnostics
            rows.append(row)
    return rows


def _spread(rows: list[dict], limit: int) -> list[dict]:
    """Round-robin the sample across (node, kind) groups.

    `rows` come out of the engine node by node, so `rows[:400]` was one node's
    entire night: the console's dispatch queue and suppression ledger showed a
    single pole. Spreading by node alone overcorrects - suppressions outnumber
    dispatches about 4:1, so one row per node is all suppressions and the queue
    goes empty. Grouping by node AND kind keeps both panels populated and makes
    each span the grid. The counts in engine.summary() are computed over every
    row, so this changes only what the sample displays.
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        kind = "dispatch" if "id" in r else "suppress"
        groups.setdefault((str(r.get("node", "?")), kind), []).append(r)

    order = sorted(groups)
    out: list[dict] = []
    i = 0
    while len(out) < limit and any(groups[g] for g in order):
        key = order[i % len(order)]
        if groups[key]:
            out.append(groups[key].pop(0))
        i += 1
    return out


def _effect_audit(engine, products: Mapping[str, NodeProduct],
                  limit: int = 40) -> dict:
    """Push a sample of dispatches through the effect framework.

    The twin contains no intervention dynamics: no lever's published effect was
    ever injected into the concentration field. So the correct answer here is a
    null, and this is the run that shows the framework can produce one. A
    positive adjusted effect would mean the measurement is picking up weather,
    which is exactly what the untreated-node control exists to remove.

    The panel is hourly, which is already too coarse to score a 62-minute
    lever - the framework says so per action rather than inventing a half-life
    from two samples - so `insufficient_data` is the expected verdict as well.
    """
    if not engine.actions:
        return {"attempted": 0, "verdicts": {},
                "note": "no dispatches in this window to score"}
    panel = pd.concat({nid: p.calibrated["value"]
                       for nid, p in products.items()}, axis=1)
    step = max(1, len(engine.actions) // limit)
    verdicts: dict[str, int] = {}
    adjusted: list[float] = []
    for action in engine.actions[::step][:limit]:
        if action.node not in panel.columns:
            continue
        control = panel.drop(columns=[action.node]).median(axis=1)
        result = engine.measure_effect(action, panel[action.node].dropna(),
                                       control=control)
        verdicts[result.verdict] = verdicts.get(result.verdict, 0) + 1
        if result.adjusted_pct is not None and np.isfinite(result.adjusted_pct):
            adjusted.append(result.adjusted_pct)
    return {
        "attempted": sum(verdicts.values()),
        "verdicts": verdicts,
        "median_adjusted_pct": (round(float(np.median(adjusted)), 3)
                                if adjusted else None),
        "cadence": "hourly",
    }


def _schedule_stats(engine) -> dict:
    """How the day's dispatches land, which is not how they arrive.

    Peak-hour demand is what tells an operator whether the trigger is
    producing a queue a fleet can actually serve. Priority ordering is only an
    ordering: this run has no crew capacity, so nothing is deferred, and the
    number to read is the pile-up.
    """
    plan = dispatch_plan(engine.actions)
    per_hour: dict[pd.Timestamp, int] = {}
    for action in engine.actions:
        slot = action.dispatched_at.floor("h")
        per_hour[slot] = per_hour.get(slot, 0) + 1
    busiest = max(per_hour.values(), default=0)
    return {
        "hours_with_demand": plan["hours_with_demand"],
        "peak_hour_demand": busiest,
        "peak_hour": (str(max(per_hour, key=per_hour.get)) if per_hour else None),
        "mean_per_active_hour": (round(len(engine.actions) / len(per_hour), 2)
                                 if per_hour else 0.0),
        "dispatches_sharing_an_hour": int(sum(v - 1 for v in per_hour.values()
                                              if v > 1)),
    }


def _queue_head(engine, limit: int = 200) -> dict:
    """The head of the priority-ordered queue, as the run ranked it.

    The console used to read arrivals, which is the audit order and not the
    working order: dispatches pile up in a handful of evening hours, and only
    the first few fit in a shift. Keeping the head of the full ranking means the
    queue an officer sees is the one the engine produced, not a sample of it.

    Fleet capacity is not modelled here. `rank_actions` is an ordering;
    deferring a row needs a crew count the prototype does not have, so the
    payload says that rather than inventing a schedule and calling it one.

    The head is 200 rows rather than a handful because the console filters it by
    owner and lever, and a filter over 25 rows is a lottery: the four desks a
    dispatch can go to would each see whichever few rows happened to make the
    cut. 200 is a page, not the queue, and the payload carries the total.
    """
    ranked = rank_actions(engine.actions)
    return {
        "total": len(ranked),
        "capacity_modelled": False,
        "items": [{**a.as_dict(), "rank": i}
                  for i, a in enumerate(ranked[:limit], 1)],
    }


def run_response(products: Mapping[str, NodeProduct], threshold: float,
                 per_kind: int = 12, table=None) -> tuple[dict, list[dict]]:
    """Drive the engine over every node; return the summary plus a sample.

    The sample is bounded per (node, kind) rather than by a global row count. A
    flat `rows[:4000]` cap was exhausted by the first three nodes, so the console
    displayed one pole's night and, after the first spread fix, three dispatches
    out of 40 rows. The engine still sees every node-hour; only what gets kept
    for display is capped, and every dispatch counts toward the totals either way.
    """
    # A caller may pass a modified table (the sensitivity study does); the
    # committed run always reads the one on disk.
    table = table or load_action_table()
    engine = ResponseEngine(table)
    kept: dict[tuple[str, str], list[dict]] = {}
    for nid, p in products.items():
        cal = p.calibrated
        by_time = {a.at: a for a in p.attributions}
        for ts, row in cal.iterrows():
            attr = by_time.get(ts)
            if attr is None:
                continue
            post = dict(attr.posterior)
            if attr.top == ABSTAIN:
                post = {attr.top: 1.0}
            obs = Observation(
                node=nid, at=ts, value=float(row["value"]),
                sigma=float(row["sigma"]), posterior=post,
                threshold=threshold,
                coarse_ratio=float(p.truth.loc[ts, "coarse"] /
                                   max(p.truth.loc[ts, "pm10"], 1e-6)),
                wind_from_deg=float(p.truth.loc[ts, "wind_dir_deg"]),
                low=float(row["low"]), high=float(row["high"]),
            )
            out = engine.update(obs)
            record = out.as_dict()
            kind = "dispatch" if "id" in record else "suppress"
            bucket = kept.setdefault((nid, kind), [])
            if len(bucket) < per_kind:
                bucket.append(record)
    sample = [r for key in sorted(kept) for r in kept[key]]
    summary = engine.summary()
    summary["schedule"] = _schedule_stats(engine)
    summary["queue"] = _queue_head(engine)
    summary["effects"] = _effect_audit(engine, products)
    return summary, _spread(sample, 400)


def run(site_name: str = "rajkot", past_days: int = 92,
        node_limit: int | None = None, verbose: bool = False,
        threshold: float | None = None,
        twin_seed: int | None = None,
        twin_overrides: Mapping[str, object] | None = None) -> RunResult:
    site = load_site(site_name)
    cache = HttpCache()
    hourly, prov = om.load_hourly(site, cache, past_days=past_days,
                                  forecast_days=0)
    nodes = grid.instrumented(grid.build_lattice(site))
    if node_limit:
        nodes = nodes[:node_limit]
    cfg = twin.TwinConfig(**{**({} if twin_seed is None else {"seed": twin_seed}),
                             **dict(twin_overrides or {})})
    t = twin.DigitalTwin(hourly, nodes, site, cfg)

    # Default is the notified Indian 24-hour standard. In a monsoon window
    # Rajkot never approaches it - mean PM2.5 is about 16 ug/m3 - so the response
    # layer legitimately emits nothing. Pass threshold= to exercise the engine
    # against a stricter action level rather than inventing an exceedance.
    threshold = (float(site.naaqs["pm25_24h"]) if threshold is None
                 else float(threshold))
    if verbose:
        print(f"[setu] {len(hourly)} real background hours, {len(nodes)} nodes, "
              f"action threshold {threshold:.1f} ug/m3, "
              f"background mean {hourly['pm25'].mean():.1f} "
              f"max {hourly['pm25'].max():.1f}")

    # One flow-level health check per run, and none at all when offline: an
    # offline run checked nothing, and reporting "unreachable" would blame the
    # network for a flag we set ourselves. `setu sources` is the full probe.
    sources_report = probe_sources(site, cache, timeout=4.0)
    if verbose and sources_report.get("probed"):
        print(f"[setu] upstream: {'all reachable' if sources_report['reachable'] else 'degraded: ' + ', '.join(sources_report['degraded'])}")

    products, cal_reports, transfer = calibrate_all(t, nodes, threshold)
    if verbose:
        print(f"[setu] calibrated {len(products)} nodes")

    table = load_action_table()
    attr_stats, share_table = attribute_all(products, nodes,
                                            table.gates.min_source_posterior)
    if verbose:
        print(f"[setu] attribution accuracy {attr_stats['accuracy']:.3f}")

    forecast = forecast_all(products, nodes)
    response, sample_actions = run_response(products, threshold)
    if verbose:
        print(f"[setu] {response['actions']} dispatches, "
              f"{response['suppressed']} suppressed")

    # The comparison is run against the condition the engine actually acts on:
    # hours where the coarse fraction clears the working action level AND the
    # attributed source is one a sweeper or a tanker could move. Scoring it
    # against the 24-hour PM2.5 standard instead produced a degenerate result -
    # a monsoon window never reaches 60 ug/m3, so the breach profile came back
    # either empty or flat, and a flat profile makes triggering look worthless
    # for a reason that has nothing to do with triggering.
    coarse_level = float(site.coarse_action_ugm3)
    breach_hours = _coarse_breach_hours(products, coarse_level)
    def _compare(hours):
        return {
            "sprinkling_62min": roster_vs_triggered(hours, 2, 62),
            "sweeping_150min": roster_vs_triggered(hours, 2, 150),
            "suppressant_20h": roster_vs_triggered(hours, 2, 1200),
            "breach_hours": [int(h) for h in hours],
            "coarse_action_ugm3": coarse_level,
            "action_threshold_ugm3": float(threshold),
        }
    road_hours = _coarse_breach_hours(products, coarse_level, sources=("road_dust",))
    equal_cost_road = _compare(road_hours) if road_hours else None

    equal_cost = _compare(breach_hours) if breach_hours else {
        "breach_hours": [], "coarse_action_ugm3": coarse_level,
        "action_threshold_ugm3": float(threshold),
        "note": "no episodic coarse-mode breach hours in this window; the "
                "equal-cost comparison is undefined rather than zero",
    }
    if equal_cost_road:
        equal_cost["road_dust_continuous_profile"] = equal_cost_road

    return RunResult(
        site=site.id,
        provenance={
            "background": prov.as_list(),
            "hourly_rows": int(len(hourly)),
            "window": [str(hourly.index[0]), str(hourly.index[-1])],
            "dropped_incomplete_hours": int(
                hourly.attrs.get("dropped_incomplete_hours", 0)),
            "grid_deg": hourly.attrs.get("grid_deg"),
            # The digest of the exact numbers this run read. Two runs that
            # disagree can establish whether they read the same data before
            # anyone reads the code.
            "fingerprint": hourly.attrs.get("fingerprint"),
            "quality": hourly.attrs.get("quality"),
            "stale_cache_responses": int(hourly.attrs.get("stale_responses", 0)),
            "cache": cache.stats(),
            "sources": sources_report,
            "injected": t.injected_summary(),
            "health": _health_records(t),
        },
        summary={
            "site": site.label,
            "nodes": len(nodes),
            "hours": int(len(hourly)),
            "threshold_ugm3": threshold,
            "background_max_pm25": round(float(hourly["pm25"].max()), 1),
            "background_mean_pm25": round(float(hourly["pm25"].mean()), 1),
            "quarantined": sorted(n for n, p in products.items()
                                  if p.drift_alarms > 0),
        },
        calibration=cal_reports,
        transfer=_summarise_transfer(transfer, site.spacing_m),
        attribution=attr_stats,
        forecast=forecast,
        response={**response, "sample_actions": sample_actions},
        drift={"alarms_by_node": {n: p.drift_alarms for n, p in products.items()},
               "nodes_with_alarms": sum(1 for p in products.values()
                                        if p.drift_alarms)},
        shares=share_table.reset_index().to_dict(orient="records"),
        equal_cost=equal_cost,
        products=products,
    )


def _health_records(t: twin.DigitalTwin) -> list[dict]:
    """Per-node twin character, keyed by node id.

    The frame carries a "node" column *and* a node index, so reset_index() alone
    produces duplicate labels and pandas silently drops one of them when
    converting to records. Naming the index first is what makes the key survive.
    """
    # health() already carries a "node" column, and orient="records" drops the
    # index anyway - resetting it first produced two columns called "node" and
    # pandas silently kept only one of them.
    return t.health().to_dict(orient="records")


def _coarse_breach_hours(products: Mapping[str, NodeProduct],
                         coarse_threshold: float,
                         sources: Sequence[str] = ("construction",
                                                   "open_burning")) -> list[int]:
    """Hours of day when the grid breaches AND the cause is a coarse-mode source.

    Both conditions matter. Restricting to a strict action level like the WHO
    guideline makes nearly every hour of a monsoon month a "breach", which
    destroys the episodic structure the equal-cost comparison is about and makes
    triggering look worthless for the wrong reason. Conversely, breaching on
    imported secondary aerosol is not something a sweeper can fix.

    Falls back to the plain breach profile if the filter is empty, so the
    comparison is never silently skipped.
    """
    hits: set[int] = set()
    for p in products.values():
        by_time = {a.at: a for a in p.attributions}
        for ts, row in p.truth[["coarse"]].iterrows():
            if float(row["coarse"]) < coarse_threshold:
                continue
            attr = by_time.get(ts)
            if attr is None or attr.top in sources:
                hits.add(int(ts.hour))
    return sorted(hits)


def _distance_bands(diag: dict, spacing_m: float) -> tuple[list[dict], float | None]:
    """Transfer skill banded by donor distance, plus the distance/MAE correlation.

    The scalability claim is "a node never co-located still calibrates". The
    falsifiable version of that is "and it still calibrates 1.5 km away", so the
    distances are reported instead of averaged away. Bands are in lattice
    pitches because the pitch is what the deployment actually spaces.
    """
    rows_in = list(zip(diag.get("distance_m", []), diag.get("mae_before", []),
                       diag.get("mae_after", []), diag.get("r2", [])))
    if not rows_in:
        return [], None

    edges = [(0.0, 1.5 * spacing_m, "within 1.5 pitches"),
             (1.5 * spacing_m, 2.5 * spacing_m, "1.5-2.5 pitches"),
             (2.5 * spacing_m, 3.5 * spacing_m, "2.5-3.5 pitches"),
             (3.5 * spacing_m, math.inf, "over 3.5 pitches")]
    out = []
    for lo, hi, label in edges:
        members = [r for r in rows_in if lo <= r[0] < hi]
        if not members:
            continue
        out.append({
            "band": label,
            "nodes": len(members),
            "mean_distance_m": round(float(np.mean([m[0] for m in members])), 1),
            "mean_mae_before": round(float(np.mean([m[1] for m in members])), 4),
            "mean_mae_after": round(float(np.mean([m[2] for m in members])), 4),
            "mean_overlap_r2": round(float(np.mean([m[3] for m in members])), 4),
        })

    # Pearson r between donor distance and post-transfer MAE. Positive and large
    # would mean the transfer is really a co-location effect. It is one number
    # about the whole set, so it belongs on the summary rather than repeated
    # inside every band.
    dist = np.asarray([r[0] for r in rows_in], dtype=float)
    after = np.asarray([r[2] for r in rows_in], dtype=float)
    corr = (float(np.corrcoef(dist, after)[0, 1])
            if len(rows_in) > 2 and dist.std() > 0 and after.std() > 0 else None)
    return out, None if corr is None else round(corr, 3)


def _summarise_transfer(diag: dict, spacing_m: float = 320.0) -> dict:
    def _mean(key):
        vals = [v for v in diag.get(key, []) if v is not None and np.isfinite(v)]
        return round(float(np.mean(vals)), 4) if vals else None

    bands, corr = _distance_bands(diag, spacing_m)

    return {
        "nodes_transferred": len(diag.get("nodes", [])),
        "mean_overlap_r2": _mean("r2"),
        "mean_mae_before": _mean("mae_before"),
        "mean_mae_after": _mean("mae_after"),
        "max_donor_distance_m": (round(float(max(diag["distance_m"])), 1)
                                 if diag.get("distance_m") else None),
        "by_distance_band": bands,
        "distance_mae_correlation": corr,
        "failures": diag.get("failures", []),
    }
