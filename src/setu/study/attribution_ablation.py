"""What each input to the source classifier buys, and what it must beat.

Two questions, answered on the same chronological train/test split:

*Which channels carry the answer?* The classifier is refitted with one group of
inputs removed at a time (a removed channel is held at zero, which a
standardised linear model reads as no information). Removing the size-fraction
channels is the case that matters: it is what a unit that reports only PM2.5
(every consumer sensor, and most low-cost reference-grade ones) can do, so the
drop in accuracy is the price of being blind to the coarse mode.

*Does a learned classifier beat the rule it is meant to replace?* The state of
the art flags dust with a fixed coarse/fine threshold and is not a classifier.
That rule is reproduced here - one threshold on the coarse share, tuned on the
training period to be as favourable to it as possible - together with the
majority-class guess, so "0.6 accuracy" is read against what no model at all
would score.

The unit of replication is the node. Per-node accuracies are compared in pairs
with a bootstrap interval; hours within a node are not independent.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from ..attribute import SourceClassifier, build_features
from ..attribute.classifier import ATTR_FEATURES
from ..config import load_signatures
from .inference import contrast_family
from .stats import paired_diff_ci, summarise

GROUPS: dict[str, tuple[str, ...]] = {
    "size_fraction": ("coarse_ratio", "log_coarse_count_ratio", "coarse_ugm3"),
    "gases": ("co_excess", "no2_excess", "o3_excess", "so2_excess"),
    "weather": ("rh_frac", "wind_speed_ms"),
    "time_of_day": ("hour_sin", "hour_cos"),
}


def _zero(features: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = features.copy()
    out[list(columns)] = 0.0
    return out


def _split(index: pd.MultiIndex, frac: float) -> np.ndarray:
    times = index.get_level_values("time")
    stamps = pd.DatetimeIndex(times.unique()).sort_values()
    cutoff = stamps[min(int(len(stamps) * frac), len(stamps) - 1)]
    return np.asarray(times < cutoff, dtype=bool)


def _scores(truth: pd.Series, predicted: pd.Series, nodes: pd.Series,
            labels: Sequence[str], proba: pd.DataFrame | None = None
            ) -> dict[str, object]:
    ok = truth.isin(labels).to_numpy()
    t, p, n = truth[ok], predicted[ok], nodes[ok]
    per_node = [float((t[n == nid] == p[n == nid]).mean())
                for nid in n.unique() if (n == nid).sum() >= 24]
    out: dict[str, object] = {
        "accuracy": round(float((t == p).mean()), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(t, p)), 4),
        "macro_f1": round(float(f1_score(t, p, average="macro",
                                         labels=list(labels), zero_division=0)), 4),
        "scored_hours": int(ok.sum()),
        "per_node_accuracy": per_node,
        "accuracy_by_node": summarise(per_node),
    }
    if proba is not None:
        cols = [c for c in labels if c in proba.columns]
        picked = proba.loc[ok, cols].to_numpy()
        idx = np.array([cols.index(v) for v in t])
        out["log_loss"] = round(float(
            -np.log(np.clip(picked[np.arange(len(t)), idx], 1e-9, 1.0)).mean()), 4)
    return out


def tune_threshold_rule(coarse_ratio: pd.Series, truth: pd.Series,
                        labels: Sequence[str]) -> dict[str, object]:
    """The fixed coarse/fine rule, tuned on training data to favour it.

    Predicts `road_dust` when the coarse share clears a threshold and otherwise
    the most common remaining source. One free parameter, searched exhaustively.
    """
    train_ok = truth.isin(labels)
    rest = truth[train_ok & (truth != "road_dust")]
    fallback = rest.value_counts().idxmax() if len(rest) else labels[0]
    best: tuple[float, float] = (-1.0, 0.5)
    for tau in np.linspace(0.05, 0.95, 91):
        pred = np.where(coarse_ratio[train_ok] >= tau, "road_dust", fallback)
        acc = float((pred == truth[train_ok]).mean())
        if acc > best[0]:
            best = (acc, float(tau))
    return {"threshold": round(best[1], 2), "fallback": fallback,
            "train_accuracy": round(best[0], 4)}


def _r(x):
    return None if x is None else float(f"{x:.6g}")


def run(twin_obj, nodes: Sequence, *, train_frac: float = 0.6,
        keep_per_node: bool = False) -> dict[str, object]:
    sigs, _ = load_signatures()
    feats = pd.concat({n.id: build_features(twin_obj.raw(n)) for n in nodes})
    labels = pd.concat({n.id: twin_obj.truth(n)["dominant_source"] for n in nodes})
    feats.index.names = labels.index.names = ["node", "time"]
    node_of = pd.Series(feats.index.get_level_values("node"), index=feats.index)
    train = _split(feats.index, train_frac)
    test = ~train

    seen = {str(v) for v in labels[train].unique()}
    present = sorted(seen & set(sigs))
    reject = sorted(seen - set(sigs))
    classes = list(present)

    def fit(drop: Sequence[str]) -> tuple[pd.Series, pd.DataFrame]:
        x = _zero(feats, drop) if drop else feats
        clf = SourceClassifier(sigs, classes=present, reject_labels=reject)
        clf.fit(x[train], labels[train])
        post = clf.posterior(x[test])
        top = post[list(clf.classes)].idxmax(axis=1)
        return top, post

    variants: dict[str, Sequence[str]] = {"full": ()}
    for name, cols in GROUPS.items():
        variants[f"without_{name}"] = cols
    variants["size_fraction_only"] = tuple(
        c for c in ATTR_FEATURES if c not in GROUPS["size_fraction"])

    truth_test, node_test = labels[test], node_of[test]
    results: dict[str, dict[str, object]] = {}
    for name, drop in variants.items():
        top, post = fit(drop)
        results[name] = _scores(truth_test, top, node_test, classes, post)

    # Baselines.
    majority = labels[train][labels[train].isin(classes)].value_counts().idxmax()
    results["majority_class"] = _scores(
        truth_test, pd.Series(majority, index=truth_test.index), node_test, classes)
    rule = tune_threshold_rule(feats.loc[train, "coarse_ratio"], labels[train], classes)
    rule_pred = pd.Series(
        np.where(feats.loc[test, "coarse_ratio"] >= rule["threshold"],
                 "road_dust", rule["fallback"]), index=truth_test.index)
    results["fixed_threshold_rule"] = {
        **_scores(truth_test, rule_pred, node_test, classes), "rule": rule}

    full = results["full"]["per_node_accuracy"]
    contrasts = {}
    paired: dict[str, list[float]] = {}
    for name, res in results.items():
        if name == "full":
            continue
        pn = res["per_node_accuracy"]
        k = min(len(pn), len(full))
        mean, lo, hi = paired_diff_ci(full[:k], pn[:k])
        contrasts[f"full_minus_{name}"] = {
            "accuracy_gain": round(mean, 3), "ci_low": round(lo, 3),
            "ci_high": round(hi, 3), "full_better": bool(lo > 0)}
        paired[f"full_minus_{name}"] = [a - b for a, b in zip(full[:k], pn[:k])]
    # Every variant is compared with the full model: one declared family.
    for name, res in contrast_family(paired).items():
        contrasts[name].update(
            unit="node", clusters=res["n"], test=f"paired sign-flip ({res['method']})",
            p=_r(res["p"]), p_floor=_r(res["floor"]), p_holm=_r(res["p_holm"]),
            holm_family=res["family_size"], significant_after_holm=res["reject_holm"])
    for res in results.values():
        if not keep_per_node:
            res.pop("per_node_accuracy", None)
    return {"classes": classes, "reject_classes": reject,
            "train_hours": int(train.sum()), "test_hours": int(test.sum()),
            "nodes": len(nodes), "variants": results, "contrasts": contrasts,
            "chance": round(1.0 / len(classes), 4),
            "note": "Labels are the digital twin's injected sources; accuracy "
                    "is recovery of a known signal, not agreement with a "
                    "field receptor study."}
