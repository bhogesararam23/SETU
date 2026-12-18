"""Negative controls: what the pipeline does when there is nothing to find.

A score that cannot fall is not evidence. Three controls, each with a stated
bound a pass must respect (see experiments/X005):

* **Permuted labels.** Train on labels shuffled across the training hours, score
  on the true labels. Accuracy must sit near chance; if it does not, the
  evaluation is leaking structure that has nothing to do with the sources.
* **Null twin.** A twin with every injected source switched off (no
  construction, burning, traffic increment, secondary growth or road
  re-suspension). The deployed classifier, trained on the real twin, is applied
  to it. It should abstain; and the response engine should dispatch nothing on a
  coarse-source trigger.
* **Shuffled inputs.** The held-out features are shuffled across hours within
  each node. If accuracy survives, the model is not using the features it is
  credited with.

A control that fails is reported as failed, with the number, not removed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..attribute import ABSTAIN, SourceClassifier, build_features
from ..config import load_action_table, load_signatures
from ..pipeline import calibrate_all, run_response
from .attribution_ablation import _split
from .inference import contrast_family
from .stats import summarise

#: Switches every injected source off while leaving sensor error, weather and
#: the regional background in place.
NULL_TWIN: Mapping[str, object] = {
    "construction_node_fraction": 0.0, "burning_node_fraction": 0.0,
    "burning_night_probability": 0.0, "traffic_fine_fraction": 0.0,
    "secondary_rh_slope": 0.0, "road_factor_low": 0.5, "road_factor_spread": 0.0,
}

COARSE_SOURCES = ("construction", "road_dust", "open_burning")


def _per_node_accuracy(truth: pd.Series, pred: pd.Series, nodes: pd.Series,
                       labels: Sequence[str]) -> list[float]:
    ok = truth.isin(labels).to_numpy()
    t, p, n = truth[ok], pred[ok], nodes[ok]
    return [float((t[n == nid] == p[n == nid]).mean())
            for nid in n.unique() if (n == nid).sum() >= 24]


def run(real_twin, null_twin, nodes: Sequence, *, threshold: float = 15.0,
        train_frac: float = 0.6, seed: int = 7) -> dict[str, object]:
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
    classes = list(present)
    chance = 1.0 / len(classes)

    def fit(y: pd.Series) -> SourceClassifier:
        return SourceClassifier(sigs, classes=present, reject_labels=reject
                                ).fit(feats[train], y)

    def predict(clf: SourceClassifier, x: pd.DataFrame) -> pd.Series:
        return clf.posterior(x)[list(clf.classes)].idxmax(axis=1)

    real = fit(labels[train])
    base = _per_node_accuracy(labels[test], predict(real, feats[test]),
                              node_of[test], classes)

    # H1: permuted labels.
    rng = np.random.default_rng(seed)
    permuted = pd.Series(rng.permutation(labels[train].to_numpy()),
                         index=labels[train].index)
    clf_perm = SourceClassifier(sigs, classes=present, reject_labels=reject
                                ).fit(feats[train], permuted)
    perm_acc = _per_node_accuracy(labels[test], predict(clf_perm, feats[test]),
                                  node_of[test], classes)

    # H4: inputs shuffled across hours within each node.
    shuffled = feats[test].copy()
    for nid in shuffled.index.get_level_values("node").unique():
        m = shuffled.index.get_level_values("node") == nid
        shuffled.loc[m, :] = shuffled.loc[m, :].sample(
            frac=1.0, random_state=int(rng.integers(1 << 31))).to_numpy()
    shuf_acc = _per_node_accuracy(labels[test], predict(real, shuffled),
                                  node_of[test], classes)

    k = min(len(base), len(perm_acc), len(shuf_acc))
    family = contrast_family({
        "H1_permuted_minus_chance": [a - chance for a in perm_acc[:k]],
        "H4_unshuffled_minus_shuffled": [a - b for a, b in zip(base[:k], shuf_acc[:k])]})

    # H2/H3: the deployed classifier on a twin with nothing injected.
    named = total = 0
    named_by_source: dict[str, int] = {}
    null_products, _, _ = calibrate_all(null_twin, nodes, threshold)
    for n in nodes:
        attrs = real.attribute(build_features(null_twin.raw(n)), node=n.id,
                               min_posterior=floor)
        total += len(attrs)
        for a in attrs:
            if a.top != ABSTAIN:
                named += 1
                named_by_source[a.top] = named_by_source.get(a.top, 0) + 1
        if n.id in null_products:
            null_products[n.id].attributions = attrs
    summary, sample = run_response(null_products, threshold, per_kind=10 ** 6,
                                   table=table)
    dispatched: dict[str, int] = {}
    for row in sample:
        if "id" in row:
            dispatched[row["source"]] = dispatched.get(row["source"], 0) + 1
    named_share = named / max(total, 1)
    null_labels = (pd.concat([null_twin.truth(n)["dominant_source"] for n in nodes])
                   .value_counts(normalize=True).round(4).to_dict())
    # For scale: how often the same classifier names a source on held-out hours
    # the *real* twin labelled regional_background.
    bg = (labels[test] == "regional_background").to_numpy()
    post = real.posterior(feats[test][bg])
    ref_named = float((post[list(real.classes)].max(axis=1) >= floor).mean())
    coarse_dispatches = sum(v for k, v in dispatched.items() if k in COARSE_SOURCES)

    return {
        "classes": classes, "chance": round(chance, 4), "nodes": len(nodes),
        "base_accuracy": summarise(base),
        "H1_permuted_labels": {
            "accuracy": summarise(perm_acc), "bound": round(chance + 0.05, 4),
            # The registered criterion is on the accuracy itself; the interval is
            # reported beside it because 16 nodes make it wide.
            "mean_within_bound": bool(np.mean(perm_acc) <= chance + 0.05),
            "ci_upper_within_bound": bool(summarise(perm_acc)["ci_high"] <= chance + 0.05)},
        "H2_null_twin_named_share": {"share": round(named_share, 4), "bound": 0.20,
                                     "within_bound": bool(named_share < 0.20),
                                     "named_by_source": named_by_source,
                                     "node_hours": int(total)},
        "H3_null_twin_dispatches": {"total": int(summary["actions"]),
                                    "by_source": dispatched,
                                    "coarse_source_dispatches": int(coarse_dispatches),
                                    "within_bound": coarse_dispatches == 0,
                                    "action_threshold_ugm3": threshold},
        "H4_shuffled_inputs": {"accuracy": summarise(shuf_acc),
                               "unshuffled": summarise(base),
                               "loss": round(float(np.mean(base[:k]) - np.mean(shuf_acc[:k])), 4),
                               "within_bound": bool(np.mean(base[:k]) - np.mean(shuf_acc[:k]) > 0.05)},
        "tests": family,
        "null_twin": dict(NULL_TWIN),
        "null_twin_label_shares": null_labels,
        "reference_named_share_on_real_background_hours": round(ref_named, 4),
        "note": "A passing control shows the evaluation is not leaking; it says "
                "nothing about real aerosol.",
    }
