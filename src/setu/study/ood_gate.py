"""Null-twin OOD Mahalanobis gate and humidity-decorrelation check (X010).

Re-reports the X005 null-twin controls for an ungated classifier, then the same
metrics with the class-conditional Mahalanobis gate on, plus in-distribution
accuracy loss and a humidity-decorrelated training variant.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..attribute import ABSTAIN, ATTR_FEATURES, SourceClassifier, build_features
from ..config import load_action_table, load_signatures
from ..pipeline import calibrate_all, run_response
from .attribution_ablation import _split
from .controls import COARSE_SOURCES, NULL_TWIN, _per_node_accuracy
from .stats import summarise

OOD_PERCENTILE = 99.0
ID_LOSS_BOUND = 0.03
NAMED_SHARE_BOUND = 0.20
SECONDARY_DROP_BOUND = 0.10


def _null_named(clf: SourceClassifier, null_twin, nodes: Sequence,
                floor: float) -> tuple[float, dict[str, int], int]:
    named = total = 0
    by_source: dict[str, int] = {}
    for n in nodes:
        attrs = clf.attribute(build_features(null_twin.raw(n)), node=n.id,
                               min_posterior=floor)
        total += len(attrs)
        for a in attrs:
            if a.top != ABSTAIN:
                named += 1
                by_source[a.top] = by_source.get(a.top, 0) + 1
    return named / max(total, 1), by_source, total


def _null_dispatches(clf: SourceClassifier, null_twin, nodes: Sequence,
                     threshold: float, floor: float) -> tuple[int, dict[str, int], int]:
    products, _, _ = calibrate_all(null_twin, nodes, threshold)
    for n in nodes:
        if n.id not in products:
            continue
        products[n.id].attributions = clf.attribute(
            build_features(null_twin.raw(n)), node=n.id, min_posterior=floor)
    summary, sample = run_response(products, threshold, per_kind=10 ** 6,
                                   table=load_action_table())
    dispatched: dict[str, int] = {}
    for row in sample:
        if "id" in row:
            dispatched[row["source"]] = dispatched.get(row["source"], 0) + 1
    coarse = sum(v for k, v in dispatched.items() if k in COARSE_SOURCES)
    return int(summary["actions"]), dispatched, int(coarse)


def _decorrelate_humidity(feats: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Shuffle rh_frac within each node so humidity cannot carry the label."""
    out = feats.copy()
    rng = np.random.default_rng(seed)
    for nid in out.index.get_level_values("node").unique():
        m = out.index.get_level_values("node") == nid
        vals = out.loc[m, "rh_frac"].to_numpy()
        out.loc[m, "rh_frac"] = rng.permutation(vals)
    return out


def run(real_twin, null_twin, nodes: Sequence, *, threshold: float = 15.0,
        train_frac: float = 0.6, seed: int = 7,
        ood_percentile: float = OOD_PERCENTILE) -> dict[str, object]:
    sigs, _ = load_signatures()
    table = load_action_table()
    floor = table.gates.min_source_posterior
    feats = pd.concat({n.id: build_features(real_twin.raw(n)) for n in nodes})
    labels = pd.concat({n.id: real_twin.truth(n)["dominant_source"] for n in nodes})
    feats.index.names = labels.index.names = ["node", "time"]
    node_of = pd.Series(feats.index.get_level_values("node"), index=feats.index)
    train = _split(feats.index, train_frac)
    test = ~train

    seen = {str(v) for v in labels[train].unique()}
    present, reject = sorted(seen & set(sigs)), sorted(seen - set(sigs))

    def fit(x: pd.DataFrame, y: pd.Series, *, ood: bool) -> SourceClassifier:
        return SourceClassifier(
            sigs, classes=present, reject_labels=reject,
            ood_gate=ood, ood_percentile=ood_percentile,
            random_state=seed).fit(x, y)

    def predict_named(clf: SourceClassifier, x: pd.DataFrame) -> pd.Series:
        # ID accuracy uses argmax over named sources only, matching X002/X005.
        return clf.posterior(x)[list(clf.classes)].idxmax(axis=1)

    base = fit(feats[train], labels[train], ood=False)
    gated = fit(feats[train], labels[train], ood=True)
    decorr_x = _decorrelate_humidity(feats[train], seed=seed + 17)
    decorr = fit(decorr_x, labels[train], ood=False)

    base_acc = _per_node_accuracy(labels[test], predict_named(base, feats[test]),
                                  node_of[test], present)
    gated_acc = _per_node_accuracy(labels[test], predict_named(gated, feats[test]),
                                   node_of[test], present)
    # Gate affects attribute(), not the raw posterior argmax used for ID
    # accuracy above. Score ID accuracy through attribute() so the cost of the
    # gate is visible: abstain counts as wrong on a named-source hour.
    def attr_labels(clf: SourceClassifier, x: pd.DataFrame) -> pd.Series:
        # attribute() is per-node; fill a series aligned to x's MultiIndex.
        out = pd.Series(index=x.index, dtype=object)
        for nid in x.index.get_level_values("node").unique():
            m = x.index.get_level_values("node") == nid
            chunk = x.loc[m]
            attrs = clf.attribute(chunk, node=str(nid), min_posterior=floor)
            out.loc[m] = [a.top for a in attrs]
        return out

    base_attr = _per_node_accuracy(labels[test], attr_labels(base, feats[test]),
                                   node_of[test], present)
    gated_attr = _per_node_accuracy(labels[test], attr_labels(gated, feats[test]),
                                    node_of[test], present)
    k = min(len(base_attr), len(gated_attr))
    id_loss = float(np.mean(base_attr[:k]) - np.mean(gated_attr[:k]))
    per_node_loss = [a - b for a, b in zip(base_attr[:k], gated_attr[:k])]

    share_u, by_u, hours_u = _null_named(base, null_twin, nodes, floor)
    share_g, by_g, hours_g = _null_named(gated, null_twin, nodes, floor)
    share_d, by_d, hours_d = _null_named(decorr, null_twin, nodes, floor)
    _, disp_u, coarse_u = _null_dispatches(base, null_twin, nodes, threshold, floor)
    _, disp_g, coarse_g = _null_dispatches(gated, null_twin, nodes, threshold, floor)

    sec_u = by_u.get("secondary", 0) / max(hours_u, 1)
    sec_d = by_d.get("secondary", 0) / max(hours_d, 1)
    sec_drop = sec_u - sec_d

    return {
        "classes": present,
        "nodes": len(nodes),
        "ood_percentile": ood_percentile,
        "ood_gate_default": False,
        "null_twin": dict(NULL_TWIN),
        "x005_baseline_ungated": {
            "H2_null_twin_named_share": {
                "share": round(share_u, 4), "bound": NAMED_SHARE_BOUND,
                "within_bound": bool(share_u < NAMED_SHARE_BOUND),
                "named_by_source": by_u, "node_hours": int(hours_u)},
            "H3_null_twin_dispatches": {
                "by_source": disp_u, "coarse_source_dispatches": int(coarse_u),
                "within_bound": coarse_u == 0}},
        "H1_gated_named_share": {
            "share": round(share_g, 4), "bound": NAMED_SHARE_BOUND,
            "within_bound": bool(share_g < NAMED_SHARE_BOUND),
            "named_by_source": by_g, "node_hours": int(hours_g)},
        "H2_gated_coarse_dispatches": {
            "by_source": disp_g, "coarse_source_dispatches": int(coarse_g),
            "within_bound": coarse_g == 0},
        "H3_id_accuracy_loss": {
            "ungated_attr_accuracy": summarise(base_attr),
            "gated_attr_accuracy": summarise(gated_attr),
            "posterior_argmax_ungated": summarise(base_acc),
            "posterior_argmax_gated_fit": summarise(gated_acc),
            "loss": round(id_loss, 4),
            "per_node_loss": summarise(per_node_loss),
            "bound": ID_LOSS_BOUND,
            "within_bound": bool(id_loss <= ID_LOSS_BOUND)},
        "H4_humidity_decorrelation": {
            "secondary_named_share_baseline": round(sec_u, 4),
            "secondary_named_share_decorrelated": round(sec_d, 4),
            "drop": round(sec_drop, 4),
            "bound": SECONDARY_DROP_BOUND,
            "within_bound": bool(sec_drop >= SECONDARY_DROP_BOUND),
            "named_by_source_decorrelated": by_d,
            "features": list(ATTR_FEATURES)},
        "note": "Gate default remains off; enabling it is the intervention under test.",
    }
