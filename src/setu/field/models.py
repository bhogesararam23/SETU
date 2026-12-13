"""Model artifacts a deployment carries between cycles.

Two things are fitted, and they are fitted from different evidence:

* **Attribution** is fitted on the digital twin (the only labelled source data
  that exists) and stored. Its sim-to-real gap is the first thing a field
  campaign must measure, and the artifact records that it was twin-trained so
  nothing downstream can forget.
* **Calibration** is fitted per node against a *co-located reference series*
  when one has been supplied. Without one the node stays on a provisional
  correction and says so; calibrating a 320 m sensor to a 10 km model would
  erase the very signal the network exists to see.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .. import grid, twin
from ..attribute import SourceClassifier, build_features
from ..calibrate.model import CalibrationModel
from ..config import Site, load_signatures
from ..errors import SetuError

ARTIFACT_VERSION = 1


def _signature_digest() -> str:
    sigs, window = load_signatures()
    blob = json.dumps({k: (v.prior_weight, v.actionable_locally)
                       for k, v in sorted(sigs.items())}) + str(window)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def attribution_path(state_dir: Path) -> Path:
    return state_dir / "models" / "attribution.joblib"


def train_attribution(hourly: pd.DataFrame, site: Site, nodes: int = 16
                      ) -> dict:
    """Fit the source classifier on the twin's raw channels and truth labels."""
    sigs, _ = load_signatures()
    lattice = grid.instrumented(grid.build_lattice(site))[:nodes]
    t = twin.DigitalTwin(hourly, lattice, site, twin.TwinConfig())
    def observable(raw: pd.DataFrame) -> pd.DataFrame:
        # A PMS5003 cannot see below 0.3 um; the field supplies n0.3 = 0, so
        # the model must be fitted on exactly that.
        raw = raw.copy()
        raw["n0.3"] = 0.0
        return raw

    feats = pd.concat([build_features(observable(t.raw(n))) for n in lattice])
    labels = pd.concat([t.truth(n)["dominant_source"] for n in lattice])
    seen = {str(v) for v in labels.unique()}
    present = sorted(seen & set(sigs))
    reject = sorted(seen - set(sigs))
    clf = SourceClassifier(sigs, classes=present, reject_labels=reject)
    clf.fit(feats, labels)
    return {
        "classifier": clf,
        "meta": {
            "artifact_version": ARTIFACT_VERSION,
            "trained_on": "digital-twin",
            "nodes": len(lattice),
            "rows": int(len(feats)),
            "classes": list(clf.classes),
            "reject": list(clf.reject),
            "sklearn": sklearn.__version__,
            "signatures": _signature_digest(),
            "window": [str(hourly.index[0]), str(hourly.index[-1])],
        },
    }


def load_attribution(state_dir: Path, hourly: pd.DataFrame, site: Site,
                     *, retrain: bool = False) -> dict:
    """The cached classifier, retrained when it is missing or no longer valid.

    "No longer valid" means the signatures file changed or scikit-learn moved
    to a version that cannot be trusted to unpickle the same model.
    """
    path = attribution_path(state_dir)
    if path.exists() and not retrain:
        try:
            art = joblib.load(path)
            m = art["meta"]
            if (m.get("artifact_version") == ARTIFACT_VERSION
                    and m.get("sklearn") == sklearn.__version__
                    and m.get("signatures") == _signature_digest()):
                return art
        except Exception:  # noqa: BLE001 - a corrupt artifact is retrained, not fatal
            pass
    art = train_attribution(hourly, site)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(art, tmp)
    tmp.replace(path)
    return art


# ---------------------------------------------------------------- calibration

def reference_path(state_dir: Path, node: str) -> Path:
    return state_dir / "reference" / f"{node}.csv"


def load_reference(state_dir: Path, node: str) -> pd.Series | None:
    """A co-located reference PM2.5 series (columns `time`, `pm25`), if any.

    Time is read as UTC. An hour with no reading is simply absent.
    """
    path = reference_path(state_dir, node)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["time"])
        s = pd.Series(df["pm25"].astype(float).to_numpy(),
                      index=pd.DatetimeIndex(df["time"]).tz_localize(None)
                      if df["time"].dt.tz is None else
                      df["time"].dt.tz_convert("UTC").dt.tz_localize(None))
    except (KeyError, ValueError, OSError) as exc:
        raise SetuError(f"unusable reference file {path}: {exc}") from exc
    return s.dropna().sort_index()


def fit_node_calibration(raw: pd.DataFrame, reference: pd.Series,
                         min_train: int = 240) -> CalibrationModel:
    """Fit one node against its reference. Raises CalibrationError if too short."""
    ref = reference.reindex(raw.index)
    return CalibrationModel(target="pm25", min_train=min_train).fit(raw, ref)


def provisional_gain(corrected: pd.DataFrame, peers: list[pd.DataFrame]
                     ) -> float:
    """A node's multiplicative gain relative to the network median.

    Over the hours both are reporting, the ratio of this node's median
    humidity-corrected PM2.5 to the median of its peers'. With fewer than
    three peers there is no median worth the name and the gain is 1.
    """
    if len(peers) < 3:
        return 1.0
    mine = corrected["pm25"]
    ref = pd.concat([p["pm25"] for p in peers], axis=1).median(axis=1)
    both = pd.concat([mine, ref], axis=1, keys=["m", "r"]).dropna()
    if len(both) < 24 or both["m"].median() <= 0:
        return 1.0
    return float(np.clip(both["r"].median() / both["m"].median(), 0.5, 2.0))
