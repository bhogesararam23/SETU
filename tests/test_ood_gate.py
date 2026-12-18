"""OOD Mahalanobis gate stays off by default and abstains when enabled."""

from pathlib import Path

import numpy as np
import pytest

from setu.attribute import ABSTAIN, SourceClassifier, build_features
from setu.config import load_signatures, load_site
from setu.errors import ConfigError
from setu.study import ood_gate

SNAP = Path(__file__).resolve().parents[1] / "data/fixtures/upstream"


@pytest.fixture(scope="module")
def fitted_pair():
    from setu import grid, twin
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(SNAP))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:8]
        real = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
        feats = pd_concat_features(real, nodes)
        labels = pd_concat_labels(real, nodes)
        cut = int(len(feats) * 0.6)
        sigs, _ = load_signatures()
        seen = {str(v) for v in labels.iloc[:cut].unique()}
        present = sorted(seen & set(sigs))
        reject = sorted(seen - set(sigs))
        off = SourceClassifier(sigs, classes=present, reject_labels=reject,
                               ood_gate=False).fit(feats.iloc[:cut], labels.iloc[:cut])
        on = SourceClassifier(sigs, classes=present, reject_labels=reject,
                              ood_gate=True, ood_percentile=99.0).fit(
            feats.iloc[:cut], labels.iloc[:cut])
        return off, on, feats.iloc[cut:], labels.iloc[cut:], real, nodes


def pd_concat_features(t, nodes):
    import pandas as pd
    f = pd.concat({n.id: build_features(t.raw(n)) for n in nodes})
    f.index.names = ["node", "time"]
    return f


def pd_concat_labels(t, nodes):
    import pandas as pd
    y = pd.concat({n.id: t.truth(n)["dominant_source"] for n in nodes})
    y.index.names = ["node", "time"]
    return y


def test_ood_gate_defaults_to_off():
    sigs, _ = load_signatures()
    clf = SourceClassifier(sigs)
    assert clf.ood_gate is False


def test_ood_percentile_out_of_range_is_refused():
    sigs, _ = load_signatures()
    with pytest.raises(ConfigError, match="ood_percentile"):
        SourceClassifier(sigs, ood_gate=True, ood_percentile=100.0)


def test_gated_fit_builds_reject_and_source_clouds(fitted_pair):
    _, on, *_ = fitted_pair
    assert on._ood
    assert set(on._ood) <= set(on.fitted_classes)
    assert set(on._ood_reject) <= set(on.reject)
    assert on._ood_reject, "reject clouds are required for the background half of the gate"
    for mu, precision, thr in on._ood.values():
        assert mu.shape[0] == precision.shape[0] == precision.shape[1]
        assert thr >= 0.0


def test_gate_can_only_abstain_never_invent_a_label(fitted_pair):
    off, on, feats, _, _, _ = fitted_pair
    node = str(feats.index.get_level_values("node")[0])
    chunk = feats.xs(node, level="node").head(200)
    a_off = off.attribute(chunk, node=node, min_posterior=0.45)
    a_on = on.attribute(chunk, node=node, min_posterior=0.45)
    named_off = {a.top for a in a_off if a.top != ABSTAIN}
    named_on = {a.top for a in a_on if a.top != ABSTAIN}
    assert named_on <= named_off | {ABSTAIN}


def test_far_away_features_are_declined_when_gate_is_on(fitted_pair):
    _, on, feats, _, _, _ = fitted_pair
    node = str(feats.index.get_level_values("node")[0])
    chunk = feats.xs(node, level="node").head(50).copy()
    # Push every channel far outside the training cloud.
    chunk.loc[:, :] = chunk.to_numpy() + 50.0
    attrs = on.attribute(chunk, node=node, min_posterior=0.0)
    assert all(a.top == ABSTAIN for a in attrs)


def test_ood_gate_study_reports_bound_fields(monkeypatch):
    from setu import grid, twin
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache
    from setu.study import controls

    monkeypatch.setenv("SETU_CACHE_DIR", str(SNAP))
    monkeypatch.setenv("SETU_OFFLINE", "1")
    site = load_site("rajkot")
    hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
    nodes = grid.instrumented(grid.build_lattice(site))[:6]
    real = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
    null = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig(**controls.NULL_TWIN))
    out = ood_gate.run(real, null, nodes, threshold=15.0)
    assert "within_bound" in out["H1_gated_named_share"]
    assert "within_bound" in out["H2_gated_coarse_dispatches"]
    assert "within_bound" in out["H3_id_accuracy_loss"]
    assert "within_bound" in out["H4_humidity_decorrelation"]
    assert out["ood_gate_default"] is False
    assert out["x005_baseline_ungated"]["H2_null_twin_named_share"]["share"] >= 0.0
