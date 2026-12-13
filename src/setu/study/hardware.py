"""Scoring the pipeline on a sensor whose errors have a physical origin.

Registered as X007. The same nodes, sources, weather and failures are run twice,
once through the base twin's gain/offset/exponent sensor and once through a
Mie-scattering optical counter (`setu.hardware`). Four things are compared:

* the calibration methods on each twin, and how the ratio of their errors moves;
* a classifier trained on the base twin and scored on the Mie twin, against one
  trained on the Mie twin (the loss is the part of the accuracy that was
  specific to the base twin's sensor);
* whether the size-fraction channels still carry the answer on Mie data.

A pass says the pipeline survives this sensor model; it says nothing about any
physical instrument, whose refractive indices and optics differ from these
assumptions.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .. import twin as twin_mod
from ..attribute import SourceClassifier, build_features
from ..config import load_signatures
from ..hardware.mie_twin import MieTwin
from . import attribution_ablation, calibration_cv
from .attribution_ablation import _split
from .controls import _per_node_accuracy
from .inference import contrast_family
from .stats import summarise


def _observable(raw: pd.DataFrame) -> pd.DataFrame:
    """Zero the sub-0.3 um bin, as the deployed model is trained."""
    raw = raw.copy()
    raw["n0.3"] = 0.0
    return raw


def _r(x):
    return None if x is None else float(f"{x:.6g}")


def run(ideal, mie: MieTwin, nodes: Sequence, *, folds: int = 5,
        threshold: float = 15.0, train_frac: float = 0.6) -> dict[str, object]:
    sigs, _ = load_signatures()
    cal_ideal = calibration_cv.run(ideal, nodes, folds=folds, threshold=threshold)
    cal_mie = calibration_cv.run(mie, nodes, folds=folds, threshold=threshold)

    def mae(block, method):
        return block["methods"][method]["mae"]["mean"]

    ratios = {m: round(mae(cal_mie, m) / mae(cal_ideal, m), 3)
              for m in calibration_cv.METHODS}

    # Classifier trained on one twin, scored on another.
    def frame(t):
        f = pd.concat({n.id: build_features(_observable(t.raw(n))) for n in nodes})
        y = pd.concat({n.id: t.truth(n)["dominant_source"] for n in nodes})
        f.index.names = y.index.names = ["node", "time"]
        return f, y

    f_i, y_i = frame(ideal)
    f_m, y_m = frame(mie)
    node_of = pd.Series(f_m.index.get_level_values("node"), index=f_m.index)
    train = _split(f_m.index, train_frac)
    test = ~train
    seen = {str(v) for v in y_m[train].unique()}
    present, reject = sorted(seen & set(sigs)), sorted(seen - set(sigs))
    classes = list(present)

    def fit(f, y):
        return SourceClassifier(sigs, classes=present, reject_labels=reject).fit(f[train], y[train])

    def acc(clf, f):
        pred = clf.posterior(f[test])[list(clf.classes)].idxmax(axis=1)
        return _per_node_accuracy(y_m[test], pred, node_of[test], classes)

    on_ideal_to_mie = acc(fit(f_i, y_i), f_m)
    on_mie = acc(fit(f_m, y_m), f_m)
    k = min(len(on_ideal_to_mie), len(on_mie))
    gap = contrast_family({"mie_trained_minus_ideal_trained": [
        a - b for a, b in zip(on_mie[:k], on_ideal_to_mie[:k])]})["mie_trained_minus_ideal_trained"]
    loss = float(np.mean(on_mie[:k]) - np.mean(on_ideal_to_mie[:k]))

    ablation = attribution_ablation.run(mie, nodes)
    return {
        "nodes": len(nodes), "chance": round(1.0 / len(classes), 4),
        "calibration_ideal": cal_ideal, "calibration_mie": cal_mie,
        "mae_ratio_mie_over_ideal": ratios,
        "classifier_transfer": {
            "trained_on_ideal_scored_on_mie": summarise(on_ideal_to_mie),
            "trained_on_mie_scored_on_mie": summarise(on_mie),
            "accuracy_loss": round(loss, 4),
            "test": {"unit": "node", "clusters": gap["n"],
                     "test": f"paired sign-flip ({gap['method']})",
                     "p": _r(gap["p"]), "p_floor": _r(gap["floor"]),
                     "holm_family": gap["family_size"],
                     "p_holm": _r(gap["p_holm"]),
                     "significant_after_holm": gap["reject_holm"]}},
        "attribution_mie": ablation,
        "optics": {"wavelength_um": 0.659, "detector_angle_deg": [35.0, 145.0],
                   "calibrant": "PSL m=1.59", "twin_hygroscopic_b": 0.0},
        "note": "The optical parameters are assumptions, not manufacturer data; "
                "results are conditional on them.",
    }
