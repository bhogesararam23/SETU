"""Source attribution from the particulate size distribution.

This is the layer the novelty claim rests on, so the claim is stated narrowly
and the honesty is structural rather than rhetorical.

What exists in the literature: Kaur, Mangin and Kelly, Atmos. Meas. Tech.
19:1077 (2026) use two thresholds on relative humidity and the sensor-reported
ratio of coarse (2.5-10 um) to submicron (0.3-1 um) mass from a Plantower
PMS5003/6003 to identify dust-dominated periods, and then correct the sensor's
PM2.5 underestimation by non-linear regression (about 50% lower mean bias error
for 97 sensors against FEM monitors). Their task is bias correction, not source
attribution; they do not name a source. They are the closest published use of
the coarse-to-submicron ratio of this sensor class, which is the channel the
attribution here also depends on.

What this module adds: a learned multinomial classifier over low-cost size
fractions, gases and meteorology, whose output is a posterior rather than a
label, and whose published size signatures enter as a prior that the model is
required to respect rather than as prose in a design document.

The prior blend is the part worth reading. Setting PRIOR_BLEND = 0.0 recovers a
pure data-driven classifier; setting it to 1.0 ignores the data entirely. It is
not a hidden knob: the validation report prints the value used, and
test_prior_blend_changes_the_result_printably fails if it turns out to be
decorative.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from ..config import Signature
from ..errors import ConfigError

#: Derived feature names. Kept explicit so a reader can audit what the model
#: is actually allowed to see.
ATTR_FEATURES: tuple[str, ...] = (
    "coarse_ratio",
    "log_coarse_count_ratio",
    "coarse_ugm3",
    "co_excess",
    "no2_excess",
    "o3_excess",
    "so2_excess",
    "rh_frac",
    "wind_speed_ms",
    "upwind_coarse_ratio",
    "hour_sin",
    "hour_cos",
)

#: Classes the classifier may name. "ambiguous" is not a class - it is what the
#: gate returns when no class clears it.
ABSTAIN = "ambiguous"

#: How a published signature's channel maps onto a model feature, and which way
#: it maps. A multiplier of -1 means the signature speaks about the complement
#: (fine share rises as coarse share falls), so the sign has to be flipped
#: before the coefficient means what the literature says it means. A mapped
#: feature of None means the channel is not in the design matrix at all - CAMS
#: mineral dust is a column quantity the node does not measure - and the pair
#: is reported as untestable rather than quietly dropped.
SIGNATURE_FEATURE_MAP: dict[str, tuple[str | None, float]] = {
    "coarse_ratio": ("coarse_ratio", 1.0),
    "fine_ratio": ("coarse_ratio", -1.0),
    "wind_speed": ("wind_speed_ms", 1.0),
    "no2_excess": ("no2_excess", 1.0),
    "co_excess": ("co_excess", 1.0),
    "rh": ("rh_frac", 1.0),
    "so2_excess": ("so2_excess", 1.0),
    "o3_excess": ("o3_excess", 1.0),
    "upwind_excess": ("upwind_coarse_ratio", 1.0),
    "dust": (None, 1.0),
}

#: How strongly the published prior is allowed to pull. 0 = ignore it.
PRIOR_BLEND = 0.5


def _rolling_median_excess(series: pd.Series, window: int = 168) -> pd.Series:
    """Excess over a TRAILING rolling median.

    A centred window is the obvious choice and is wrong: it lets the baseline at
    09:00 know what the concentration will be at 15:00, so a model fitted on the
    first two-thirds is scored against features that already contain the test
    period. Trailing keeps every feature computable at the moment it is reported.
    """
    base = series.rolling(window, min_periods=48).median()
    return (series - base).clip(lower=0.0)


def build_features(raw: pd.DataFrame,
                   upwind_coarse_ratio: pd.Series | None = None) -> pd.DataFrame:
    """Turn a node's raw channels into the attribution design matrix.

    `upwind_coarse_ratio` is supplied by the caller because it is a *network*
    quantity: a node cannot tell regional transport from local emissions on its
    own, which is the entire reason SETU is a grid rather than a sensor.
    """
    f = pd.DataFrame(index=raw.index)
    pm10 = raw["pm10"].astype(float).clip(lower=1e-6)
    f["coarse_ratio"] = ((pm10 - raw["pm25"].astype(float)) / pm10).clip(0.0, 1.0)
    coarse_bins = raw["n2.5"].astype(float) + raw["n5.0"].astype(float) + raw["n10.0"].astype(float)
    fine_bins = raw["n0.3"].astype(float) + raw["n0.5"].astype(float) + 1.0
    f["log_coarse_count_ratio"] = np.log1p(coarse_bins / fine_bins)
    f["coarse_ugm3"] = (pm10 - raw["pm25"].astype(float)).clip(lower=0.0)
    f["co_excess"] = _rolling_median_excess(raw["co"].astype(float))
    f["no2_excess"] = _rolling_median_excess(raw["no2"].astype(float))
    f["o3_excess"] = _rolling_median_excess(raw["o3"].astype(float))
    f["so2_excess"] = _rolling_median_excess(raw["so2"].astype(float))
    f["rh_frac"] = np.clip(raw["rh"].astype(float) / 100.0, 0.0, 1.0)
    f["wind_speed_ms"] = raw["wind_speed_ms"].astype(float)
    if upwind_coarse_ratio is None:
        f["upwind_coarse_ratio"] = 0.0
    else:
        f["upwind_coarse_ratio"] = upwind_coarse_ratio.reindex(raw.index).fillna(0.0)
    hour = raw.index.hour.to_numpy()
    f["hour_sin"] = np.sin(2 * math.pi * hour / 24.0)
    f["hour_cos"] = np.cos(2 * math.pi * hour / 24.0)
    return f.loc[:, list(ATTR_FEATURES)]


@dataclasses.dataclass(frozen=True)
class Attribution:
    at: pd.Timestamp
    node: str
    posterior: Mapping[str, float]
    top: str
    entropy: float
    actionable: bool
    margin: float

    def as_dict(self) -> dict[str, object]:
        return {
            "at": str(self.at),
            "node": self.node,
            "posterior": {k: round(v, 4) for k, v in self.posterior.items()},
            "top": self.top,
            "margin": round(self.margin, 4),
            "entropy": round(self.entropy, 4),
            "actionable": self.actionable,
        }


class SourceClassifier:
    def __init__(self, signatures: Mapping[str, Signature],
                 blend: float = PRIOR_BLEND, random_state: int = 20261010,
                 c_param: float = 1.0,
                 classes: Sequence[str] | None = None,
                 reject_labels: Sequence[str] = (),
                 ood_gate: bool = False,
                 ood_percentile: float = 99.0):
        """`classes` restricts the fitted label set.

        A short run over few nodes may never contain a rare source - a
        twelve-day construction campaign does not appear in a 45-day window at
        all if none of the sampled nodes sit near a site. Refusing to fit is
        right for a validation run but too restrictive for an exploratory run, so the caller can
        narrow the class set instead; the priors are renormalised over what
        remains and the exclusion is reported rather than hidden.

        `reject_labels` names the labels that are not sources at all - the
        twin's regional_background and mixed hours, where nothing was injected
        or no single source won. They are fitted as classes so the model learns
        what an uneventful hour looks like, but they are never emitted as a
        answer: winning on a reject label comes back as the abstain token.
        Without them the classifier is made to pick a culprit on every hour,
        which is exactly the confabulation the twin's labeller went out of its
        way to avoid, and the shares it reports stop describing the city and
        start describing its own forced choices.

        `ood_gate` (default off) adds two Mahalanobis checks on the
        standardised features after the usual posterior gate. A named source
        is kept only when the hour (1) sits *outside* every reject
        (background / mixed) training cloud and (2) sits *inside* the
        predicted source class cloud, each at the registered percentile.
        Null-twin and other uneventful hours fail (1); feature garbage far
        from every class fails (2). Thresholds are fitted on training rows;
        they are not a field false-alarm rate.
        """
        if not 0.0 <= blend <= 1.0:
            raise ConfigError("blend must be in [0, 1]")
        if not 50.0 <= ood_percentile < 100.0:
            raise ConfigError("ood_percentile must be in [50, 100)")
        available = set(signatures)
        chosen = tuple(sorted(classes)) if classes is not None else tuple(sorted(available))
        missing = set(chosen) - available
        if missing:
            raise ConfigError(f"unknown sources requested: {sorted(missing)}")
        self.classes = chosen
        self.excluded = tuple(sorted(available - set(chosen)))
        self.reject = tuple(sorted(set(reject_labels)))
        clash = set(self.reject) & set(self.classes)
        if clash:
            raise ConfigError(
                f"reject labels {sorted(clash)} are source classes too")
        self.fitted_classes = self.classes + self.reject
        raw = np.array([signatures[c].prior_weight for c in self.classes])
        total = float(raw.sum())
        if total <= 0:
            raise ConfigError("requested classes carry zero prior mass")
        self.prior = raw / total
        self.actionable = np.array([signatures[c].actionable_locally
                                    for c in self.classes])
        self.blend = blend
        self.random_state = random_state
        self.c_param = c_param
        self.ood_gate = bool(ood_gate)
        self.ood_percentile = float(ood_percentile)
        self._model: LogisticRegression | None = None
        self._mu: np.ndarray | None = None
        self._sd: np.ndarray | None = None
        # Per fitted class: mean, precision (inv cov), squared-Mahalanobis threshold.
        # Reject clouds refuse naming while the hour still looks uneventful;
        # source clouds refuse naming when the hour is outside the predicted class.
        self._ood: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._ood_reject: tuple[str, ...] = ()

    # -- fit ---------------------------------------------------------------
    def fit(self, features: pd.DataFrame, labels: pd.Series) -> SourceClassifier:
        X, y = self._align(features, labels)
        if len(y) < 500:
            raise ConfigError(f"only {len(y)} labelled hours; refusing to fit")
        missing = set(self.fitted_classes) - set(np.unique(y))
        if missing:
            raise ConfigError(f"training set never contains {sorted(missing)}")
        self._mu = X.mean(axis=0)
        self._sd = np.where(X.std(axis=0) < 1e-9, 1.0, X.std(axis=0))
        # scikit-learn removed `multi_class` in 1.9 - multinomial is now the
        # only behaviour for lbfgs with more than two classes. Fall back for
        # older installs so a clone works either way.
        # A loose optimizer stop can leave runner-dependent coefficient drift
        # large enough to flip source labels at the response posterior floor.
        # Tight convergence makes the fitted convex objective materially less
        # sensitive to floating-point differences between CI hosts.
        # scikit-learn 1.10 renamed the inverse regularisation strength `C` to
        # its reciprocal `alpha` and warns on the old name. Same objective
        # either way; use whichever name the installed version accepts.
        if "alpha" in LogisticRegression().get_params():
            strength = {"alpha": 1.0 / self.c_param}
        else:
            strength = {"C": self.c_param}
        common = dict(**strength, max_iter=10000, tol=1e-10,
                      class_weight="balanced", random_state=self.random_state)
        try:
            self._model = LogisticRegression(**common)
        except TypeError:  # pragma: no cover - depends on installed version
            self._model = LogisticRegression(multi_class="multinomial", **common)
        # BLAS/OpenMP reductions can vary at the last bits with the runner's
        # thread schedule. Those tiny posterior changes cross hard response
        # gates and move integer dispatch counts. Keep this scientific decision
        # boundary single-threaded so an identical input yields identical labels.
        Z = (X - self._mu) / self._sd
        with threadpool_limits(limits=1):
            self._model.fit(Z, y)
        self._ood = {}
        self._ood_reject = ()
        if self.ood_gate:
            self._ood = self._fit_ood_clouds(Z, y)
            self._ood_reject = tuple(lab for lab in self.reject if lab in self._ood)
        return self

    def _fit_ood_clouds(self, Z: np.ndarray, y: np.ndarray
                        ) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        """Mahalanobis clouds for every fitted class that has enough rows."""
        out: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        n_feat = Z.shape[1]
        for label in self.fitted_classes:
            rows = Z[y == label]
            if len(rows) < n_feat + 2:
                continue
            mu = rows.mean(axis=0)
            centred = rows - mu
            cov = (centred.T @ centred) / max(len(rows) - 1, 1)
            cov = cov + 1e-4 * np.eye(n_feat)
            try:
                precision = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                precision = np.linalg.pinv(cov)
            d2 = np.einsum("ij,jk,ik->i", centred, precision, centred)
            thr = float(np.percentile(d2, self.ood_percentile))
            out[str(label)] = (mu, precision, thr)
        return out

    def mahalanobis2(self, features: pd.DataFrame, label: str) -> np.ndarray:
        """Squared Mahalanobis distance of each row to a fitted class cloud."""
        if self._model is None or self._mu is None or self._sd is None:
            raise ConfigError("call fit() first")
        if label not in self._ood:
            raise ConfigError(f"no OOD cloud for class {label!r}")
        X = features.loc[:, list(ATTR_FEATURES)].astype(float).to_numpy()
        Z = (np.nan_to_num(X, nan=0.0) - self._mu) / self._sd
        mu, precision, _ = self._ood[label]
        centred = Z - mu
        return np.einsum("ij,jk,ik->i", centred, precision, centred)

    def _align(self, features: pd.DataFrame, labels: pd.Series
               ) -> tuple[np.ndarray, np.ndarray]:
        common = features.index.intersection(labels.index)
        f = features.loc[common, list(ATTR_FEATURES)].astype(float)
        lab = labels.loc[common].astype(str)
        keep = f.notna().all(axis=1) & lab.isin(self.fitted_classes)
        return f[keep].to_numpy(), lab[keep].to_numpy()

    # -- predict -----------------------------------------------------------
    def posterior(self, features: pd.DataFrame) -> pd.DataFrame:
        if self._model is None:
            raise ConfigError("call fit() first")
        X = features.loc[:, list(ATTR_FEATURES)].astype(float).to_numpy()
        Z = (np.nan_to_num(X, nan=0.0) - self._mu) / self._sd
        # Match the deterministic execution policy used during fitting.
        with threadpool_limits(limits=1):
            p = self._model.predict_proba(Z)
        # sklearn sorts the label set it fitted, and reject labels interleave
        # with the sources alphabetically - so everything below indexes by
        # name, never by position.
        names = list(self._model.classes_)

        # Prior odds adjustment. blend=0 leaves the learned posterior alone;
        # blend=1 discards it. The exponent is applied to the ratio of prior to
        # uniform so a class the literature says is rare cannot be conjured by
        # one unusual humidity reading. Reject labels carry the uniform prior:
        # there is no published apportionment for "nothing was injected here",
        # so their mass is whatever the data says and nothing else.
        if self.blend > 0:
            uniform = 1.0 / len(names)
            source_pos = {c: i for i, c in enumerate(self.classes)}
            prior = np.array([
                float(self.prior[source_pos[n]]) if n in source_pos else uniform
                for n in names])
            tilt = (prior / uniform) ** self.blend
            p = p * tilt
            p = p / p.sum(axis=1, keepdims=True)

        out = pd.DataFrame(p, index=features.index, columns=names)
        out["entropy"] = -(out * np.log(out.clip(lower=1e-12))).sum(axis=1) / math.log(
            len(names))
        top = out[names].idxmax(axis=1)
        ordered = np.sort(out[names].to_numpy(), axis=1)
        out["top"] = top
        out["margin"] = ordered[:, -1] - ordered[:, -2]
        return out

    def attribute(self, features: pd.DataFrame, node: str,
                  min_posterior: float = 0.45) -> list[Attribution]:
        post = self.posterior(features)
        ood_d2: dict[str, np.ndarray] = {}
        if self.ood_gate and self._ood:
            for label in self._ood:
                ood_d2[label] = self.mahalanobis2(features, label)
        out: list[Attribution] = []
        for i, (at, row) in enumerate(post.iterrows()):
            top = str(row["top"])
            # The posterior dict keeps the reject mass, so the evidence pack
            # shows why the hour was declined rather than only that it was.
            spread = {c: float(row[c]) for c in self.fitted_classes}
            if top in self.reject:
                out.append(Attribution(
                    at=at, node=node, posterior=spread, top=ABSTAIN,
                    entropy=float(row["entropy"]), actionable=False,
                    margin=float(row["margin"])))
                continue
            conf = float(row[top])
            is_actionable = bool(self.actionable[self.classes.index(top)])
            clear = conf >= min_posterior
            if clear and self.ood_gate:
                if not self._ood:
                    clear = False
                else:
                    # Still inside any reject cloud → uneventful.
                    for label in self._ood_reject:
                        _, _, thr = self._ood[label]
                        if float(ood_d2[label][i]) <= thr:
                            clear = False
                            break
                    # Outside the predicted source cloud → not that source.
                    if clear:
                        cloud = self._ood.get(top)
                        if cloud is None:
                            clear = False
                        else:
                            _, _, thr = cloud
                            if float(ood_d2[top][i]) > thr:
                                clear = False
            out.append(Attribution(
                at=at, node=node,
                posterior=spread,
                top=top if clear else ABSTAIN,
                entropy=float(row["entropy"]),
                actionable=bool(clear and is_actionable),
                margin=float(row["margin"]),
            ))
        return out

    # -- diagnostics -------------------------------------------------------
    def feature_importance(self, features: pd.DataFrame, labels: pd.Series,
                           n_repeats: int = 10,
                           random_state: int | None = None) -> pd.DataFrame:
        """Permutation importance of each channel on held-out accuracy.

        Coefficients say which way a feature pushes a class; this says how much
        the prediction would fall apart without it. The two can disagree - a
        feature can carry a strong sign and matter little once its correlated
        neighbours are in the model - and the disagreement is worth seeing,
        because a feature that is load-bearing and mis-signed is exactly the
        spurious correlation this layer's sign check exists to catch.

        Scored on whatever segment the caller passes, which in the pipeline is
        the held-out third: importance measured on the training rows only would
        describe how well the model memorised them.
        """
        from sklearn.inspection import permutation_importance

        if self._model is None:
            raise ConfigError("call fit() first")
        X, y = self._align(features, labels)
        if len(y) < 100:
            raise ConfigError(
                f"only {len(y)} rows to score importance on; refusing - a "
                "repeated shuffle over a handful of rows is noise with a "
                "confidence interval"
            )
        Z = (X - self._mu) / self._sd
        result = permutation_importance(
            self._model, Z, y, n_repeats=n_repeats,
            random_state=(self.random_state if random_state is None
                          else random_state),
            scoring="accuracy", n_jobs=1,
        )
        out = pd.DataFrame({
            "feature": list(ATTR_FEATURES),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }).set_index("feature")
        return out.sort_values("importance_mean", ascending=False)

    def signature_agreement(self, signatures: Mapping[str, Signature]
                            ) -> pd.DataFrame:
        """Every published direction, scored against the learned coefficient.

        The sign check this replaces read three hand-picked coefficients, which
        is the minimum that can be quoted and not the maximum that can be
        checked: signatures.yaml declares a dozen and a half directions across
        the five sources, and a classifier that contradicts any load-bearing one
        has found a spurious correlation however good its accuracy looks.

        "flat" directions carry no sign requirement, so they are reported with
        their coefficient but never marked as a disagreement - judging a weak
        prior on its sign would be testing the paper, not the model. Channels
        the node does not measure come back with feature=None so a reader can
        see what was not checked rather than inferring it from a short table.
        """
        if self._model is None:
            raise ConfigError("call fit() first")
        coefs = self.coefficients()
        rows: list[dict[str, object]] = []
        for source in self.classes:
            spec = signatures.get(source)
            if spec is None:
                continue
            for name, (direction, strength) in spec.features.items():
                mapped, polarity = SIGNATURE_FEATURE_MAP.get(name, (None, 1.0))
                if mapped is None:
                    rows.append({
                        "source": source, "signature_feature": name,
                        "feature": None, "direction": direction,
                        "strength": round(float(strength), 3),
                        "coefficient": None, "agrees": None,
                        "note": "channel not measured by the node",
                    })
                    continue
                coef = float(coefs.loc[source, mapped]) * polarity
                agrees: bool | None
                if direction == "flat":
                    agrees = None
                else:
                    agrees = bool(coef > 0.0) == (direction == "up")
                rows.append({
                    "source": source, "signature_feature": name,
                    "feature": mapped, "direction": direction,
                    "strength": round(float(strength), 3),
                    "coefficient": round(coef, 4), "agrees": agrees,
                    "note": ("sign not required" if direction == "flat"
                             else ""),
                })
        return pd.DataFrame(rows)

    def coefficients(self) -> pd.DataFrame:
        """Per-class standardised coefficients, so the model is inspectable.

        If the learned signs contradict the published signatures, that is a
        finding worth seeing rather than a detail buried in a pickle.
        """
        if self._model is None:
            raise ConfigError("call fit() first")
        # Rows follow the label set sklearn fitted, which interleaves reject
        # labels with the sources - named, not positional.
        return pd.DataFrame(self._model.coef_,
                            index=list(self._model.classes_),
                            columns=list(ATTR_FEATURES))

    def log_loss(self, features: pd.DataFrame, labels: pd.Series) -> float:
        X, y = self._align(features, labels)
        p = self.posterior(pd.DataFrame(X, columns=list(ATTR_FEATURES),
                                        index=features.index[: len(X)]))
        names = list(self._model.classes_)
        return float(log_loss(y, p[names].to_numpy(), labels=names))

    def confidence_calibration(self, features: pd.DataFrame, labels: pd.Series,
                               n_bins: int = 10) -> pd.DataFrame:
        """Reliability of the top-class posterior, binned by confidence.

        Every downstream gate is phrased as a probability - the response engine
        refuses to act below `min_source_posterior` - so the probability has to
        mean something. A classifier whose 0.70 hours are right 55% of the time
        has a gate that reads stricter than it is, and the operator has no way
        to see that from an accuracy number averaged over all hours.

        Equal-width bins on confidence, the standard reliability diagram:
        comparing quantile bins would hide the tail, and the tail is where the
        gate lives. Empty bins are dropped rather than reported as zero-count
        rows with a fabricated accuracy.
        """
        if self._model is None:
            raise ConfigError("call fit() first")
        if n_bins < 2:
            raise ConfigError("n_bins must be at least 2")
        X, y = self._align(features, labels)
        if len(y) < 100:
            raise ConfigError(
                f"only {len(y)} rows to calibrate against; refusing - a "
                "reliability curve over a handful of rows is weather"
            )
        p = self.posterior(pd.DataFrame(X, columns=list(ATTR_FEATURES),
                                        index=range(len(X))))
        cols = list(self.classes)
        top = p[cols].idxmax(axis=1).to_numpy()
        confidence = p[cols].max(axis=1).to_numpy()
        correct = (top == y).astype(float)

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        which = np.clip(np.digitize(confidence, edges[1:-1], right=True),
                        0, n_bins - 1)
        rows = []
        for b in range(n_bins):
            mask = which == b
            if not bool(mask.any()):
                continue
            acc = float(correct[mask].mean())
            conf = float(confidence[mask].mean())
            rows.append({
                "bin_lo": round(float(edges[b]), 3),
                "bin_hi": round(float(edges[b + 1]), 3),
                "n": int(mask.sum()),
                "mean_confidence": round(conf, 4),
                "accuracy": round(acc, 4),
                "gap": round(abs(acc - conf), 4),
            })
        return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    """ECE: the count-weighted |accuracy - confidence| over the bins.

    Reads the table confidence_calibration() returns rather than the raw
    predictions, so the number in the report and the table under it are
    computed from the same rows and cannot drift apart.
    """
    if table.empty:
        return float("nan")
    total = float(table["n"].sum())
    if total <= 0:
        return float("nan")
    return float((table["n"] * table["gap"]).sum() / total)


def seasonal_shares(attributions: Sequence[Attribution]) -> pd.Series:
    """Time share per source, for comparison against receptor studies.

    This is the cross-check the design promised: if SETU says construction is
    40% of the year where chemical mass balance says 0-15%, the classifier is
    wrong and the report has to say so.
    """
    labels = [a.top for a in attributions if a.top != ABSTAIN]
    if not labels:
        return pd.Series(dtype=float)
    counts = pd.Series(labels).value_counts(normalize=True)
    return counts.rename("share")


def compare_to_receptor(shares: pd.Series, published: Mapping[str, tuple[float, float]]
                        ) -> pd.DataFrame:
    """Flag every source whose SETU share falls outside the published range."""
    rows = []
    for source, (lo, hi) in published.items():
        observed = float(shares.get(source, 0.0))
        rows.append({
            "source": source,
            "setu_share": round(observed, 4),
            "published_low": lo,
            "published_high": hi,
            "within": bool(lo <= observed <= hi),
        })
    return pd.DataFrame(rows).set_index("source")
