"""Scoring the pipeline against a sensor that loses coarse particles.

Registered as X009. The Mie counter of X007 transmits every size equally. Here
an inlet transmission 1/(1 + (d/d50)^3) is added at d50 of 6, 4 and 2.5 um and
compared with no loss, on the same nodes, sources, weather and failures:

* H1 how much coarse mass the sensor still reports (R, defined below);
* H2 whether PM2.5 calibration moves;
* H3 the accuracy a classifier trained without loss gives up when the sensor
  loses coarse particles;
* H4 whether the size-fraction channels are worth less;
* H5 how much recall on construction and road dust is lost.

The transmission curve is an assumption. A result is conditional on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .. import twin as twin_mod
from ..attribute import SourceClassifier, build_features
from ..config import load_signatures
from ..hardware.mie_twin import MieTwin
from ..hardware.opc import Inlet, OpticalCounter
from . import attribution_ablation, calibration_cv
from .attribution_ablation import _split
from .controls import _per_node_accuracy
from .hardware import _observable
from .inference import sign_flip_test
from .stats import summarise

D50S = (6.0, 4.0, 2.5)
COARSE_SOURCES = ("construction", "road_dust")
MIN_TRUE_COARSE = 2.0


def make_twins(hourly, site, nodes) -> dict[str, MieTwin]:
    """One Mie twin per setting; the first, `none`, is the lossless reference."""
    cfg = twin_mod.TwinConfig(hygroscopic_b=0.0)
    out = {"none": MieTwin(hourly, nodes, site, cfg, counter=OpticalCounter())}
    for d50 in D50S:
        out[f"{d50:g}"] = MieTwin(hourly, nodes, site, cfg,
                                  counter=OpticalCounter(inlet=Inlet(d50)))
    return out


def coarse_retention(base: MieTwin, lossy: MieTwin, nodes: Sequence) -> dict[str, object]:
    """R: mean over live nodes of median(raw coarse | loss) / median(raw coarse | none),
    over hours whose true coarse mass exceeds 2 ug/m3."""
    ratios = {}
    for n in nodes:
        a, b = base.raw(n), lossy.raw(n)
        if a.attrs.get("dead"):
            continue
        hours = base.truth(n)["coarse"] > MIN_TRUE_COARSE
        if int(hours.sum()) < 24:
            continue
        den = float(a.loc[hours, "coarse"].median())
        if den > 0:
            ratios[n.id] = float(b.loc[hours, "coarse"].median()) / den
    return {"R": float(np.mean(list(ratios.values()))) if ratios else float("nan"),
            "per_node": ratios, "summary": summarise(list(ratios.values()))}


def _frames(t, nodes):
    f = pd.concat({n.id: build_features(_observable(t.raw(n))) for n in nodes})
    y = pd.concat({n.id: t.truth(n)["dominant_source"] for n in nodes})
    f.index.names = y.index.names = ["node", "time"]
    return f, y


def run(hourly, site, nodes: Sequence, *, folds: int = 5, threshold: float = 15.0,
        train_frac: float = 0.6, twins: Mapping[str, MieTwin] | None = None
        ) -> dict[str, object]:
    sigs, _ = load_signatures()
    twins = twins or make_twins(hourly, site, nodes)
    base = twins["none"]

    cal = {k: calibration_cv.run(t, nodes, folds=folds, threshold=threshold)
           for k, t in twins.items()}
    boosted = {k: cal[k]["methods"]["boosted"]["mae"]["mean"] for k in cal}
    retention = {k: coarse_retention(base, t, nodes) for k, t in twins.items() if k != "none"}

    frames = {k: _frames(t, nodes) for k, t in twins.items()}
    f0, y0 = frames["none"]
    node_of = pd.Series(f0.index.get_level_values("node"), index=f0.index)
    train = _split(f0.index, train_frac)
    test = ~train
    seen = {str(v) for v in y0[train].unique()}
    present, reject = sorted(seen & set(sigs)), sorted(seen - set(sigs))
    classes = list(present)

    def fit(f, y):
        return SourceClassifier(sigs, classes=present, reject_labels=reject).fit(f[train], y[train])

    def predict(clf, f):
        return clf.posterior(f[test])[list(clf.classes)].idxmax(axis=1)

    clf_none = fit(f0, y0)
    pred_none = predict(clf_none, f0)
    acc_none = _per_node_accuracy(y0[test], pred_none, node_of[test], classes)
    hit = y0[test].isin(COARSE_SOURCES)
    recall_none = float((pred_none[hit] == y0[test][hit]).mean())

    per_setting: dict[str, dict[str, object]] = {}
    for key, (f, y) in frames.items():
        if key == "none":
            continue
        # classifier trained without loss, scored on the lossy sensor
        pred_t = predict(clf_none, f)
        acc_t = _per_node_accuracy(y[test], pred_t, node_of[test], classes)
        # classifier trained on the lossy sensor itself
        clf_in = fit(f, y)
        acc_in = _per_node_accuracy(y[test], predict(clf_in, f), node_of[test], classes)
        k = min(len(acc_t), len(acc_in))
        loss_vs_in = [a - b for a, b in zip(acc_in[:k], acc_t[:k])]
        recall_t = float((pred_t[hit] == y[test][hit]).mean())
        ab = attribution_ablation.run(twins[key], nodes, keep_per_node=True)
        gain_loss = ab["variants"]["without_size_fraction"]["per_node_accuracy"]
        gain_full = ab["variants"]["full"]["per_node_accuracy"]
        per_setting[key] = {
            "coarse_retention": retention[key],
            "boosted_mae": boosted[key],
            "boosted_mae_change": boosted[key] / boosted["none"] - 1.0,
            "classifier": {
                "trained_without_loss": summarise(acc_t),
                "trained_on_this_sensor": summarise(acc_in),
                "accuracy_loss": float(np.mean(loss_vs_in)),
                "test": sign_flip_test(loss_vs_in)},
            "coarse_recall": {"trained_without_loss_scored_here": recall_t,
                              "lossless": recall_none,
                              "fall": recall_none - recall_t},
            "ablation": {"full": summarise(gain_full),
                         "without_size_fraction": summarise(gain_loss),
                         "gain_mean": float(np.mean(
                             np.array(gain_full[:min(len(gain_full), len(gain_loss))])
                             - np.array(gain_loss[:min(len(gain_full), len(gain_loss))]))),
                         "per_node_gain": [a - b for a, b in zip(gain_full, gain_loss)]}}
    # the lossless gain, per node, for the paired comparison in H4
    ab0 = attribution_ablation.run(base, nodes, keep_per_node=True)
    g0 = [a - b for a, b in zip(ab0["variants"]["full"]["per_node_accuracy"],
                                ab0["variants"]["without_size_fraction"]["per_node_accuracy"])]
    for key, rec in per_setting.items():
        g = rec["ablation"]["per_node_gain"]
        k = min(len(g), len(g0))
        diff = [a - b for a, b in zip(g0[:k], g[:k])]        # positive: gain shrank
        rec["ablation"]["lossless_gain_mean"] = float(np.mean(g0))
        rec["ablation"]["gain_shrinkage"] = float(np.mean(diff))
        rec["ablation"]["test"] = sign_flip_test(diff)
        rec["ablation"].pop("per_node_gain")
    return {
        "nodes": len(nodes), "d50_um": list(D50S), "k": 3.0,
        "inlet_form": "eta(d) = 1/(1+(d/d50)^k) on the wet diameter",
        "lossless": {"boosted_mae": boosted["none"], "classifier_accuracy": summarise(acc_none),
                     "coarse_recall": recall_none,
                     "ablation_gain_mean": per_setting[f"{D50S[0]:g}"]["ablation"]["lossless_gain_mean"]},
        "settings": per_setting,
        "note": "The transmission curve, its steepness and the d50 grid are assumptions; "
                "results are conditional on them and describe no particular instrument.",
    }
