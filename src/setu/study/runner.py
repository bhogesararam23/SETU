"""Run the studies and write `results/study/*.json` and `results/STUDY.md`."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from .. import grid, pipeline, twin
from ..config import load_action_table, load_site
from ..io import openmeteo as om
from ..io.cache import HttpCache
from ..report import RESULTS_DIR
from . import (
    attribution_ablation,
    calibration_cv,
    controls,
    drift_monitor,
    forecast_honesty,
    hardware,
    inlet,
    misspecification,
    multi_seed,
    ood_gate,
    pooled_colocation,
    realdata,
    robustness,
    sensitivity,
)

STUDIES = ("calibration", "attribution", "sensitivity", "robustness",
           "controls", "misspecification", "hardware", "realdata", "inlet",
           "ood_gate", "drift_monitor", "multi_seed", "forecast_honesty",
           "pooled_colocation", "fleet_faults", "detector_robustness", "arrival_model", "reconciliation")
DEFAULT_SEEDS = (20261010, 7, 19, 101, 2027)


def _f(v, d=2) -> str:
    return "n/a" if v is None else f"{v:.{d}f}"


def _test(v: dict) -> str:
    """The test behind a contrast, with its unit, floor and family correction."""
    if v.get("p") is None:
        return "no test (too few clusters)"
    return (f"{v['test']} over {v['clusters']} {v['unit']}s, p = {v['p']:.3g} "
            f"(floor {v['p_floor']:.2g}), Holm over {v['holm_family']}: "
            f"{v['p_holm']:.3g} "
            f"({'significant' if v['significant_after_holm'] else 'not significant'})")


def _ci(s: dict, d=2) -> str:
    return f"{_f(s['mean'], d)} ({_f(s['ci_low'], d)} to {_f(s['ci_high'], d)})"


def run_all(*, which: Sequence[str] = STUDIES, nodes: int = 16, days: int = 92,
            threshold: float = 15.0, seeds: Sequence[int] = DEFAULT_SEEDS,
            robustness_nodes: int = 12, log: Callable[[str], None] = print
            ) -> dict[str, object]:
    site = load_site("rajkot")
    hourly, prov = om.load_hourly(site, HttpCache(), past_days=days, forecast_days=0)
    lattice = grid.instrumented(grid.build_lattice(site))[:nodes]
    t = twin.DigitalTwin(hourly, lattice, site, twin.TwinConfig())
    out: dict[str, object] = {
        "provenance": {"fingerprint": hourly.attrs.get("fingerprint"),
                       "window": [str(hourly.index[0]), str(hourly.index[-1])],
                       "nodes": nodes, "threshold_ugm3": threshold,
                       "source": "digital twin over real CAMS/IFS background"}}
    started = time.monotonic()

    def stage(name: str) -> None:
        log(f"[study] {name} ({time.monotonic() - started:.0f}s elapsed)")

    if "calibration" in which:
        stage("calibration cross-validation")
        out["calibration"] = calibration_cv.run(t, lattice, threshold=threshold)
    if "attribution" in which:
        stage("attribution ablation")
        out["attribution"] = attribution_ablation.run(t, lattice)
    if "sensitivity" in which:
        stage("sensitivity")
        products, _, _ = pipeline.calibrate_all(t, lattice, threshold)
        table = load_action_table()
        pipeline.attribute_all(products, lattice, table.gates.min_source_posterior)
        out["sensitivity"] = sensitivity.run(
            products, threshold, float(site.coarse_action_ugm3), table=table)
    if "robustness" in which:
        stage(f"robustness over {len(seeds)} seeds")
        out["robustness"] = robustness.run(
            list(seeds), nodes=robustness_nodes, days=days, threshold=threshold)
    if "controls" in which:
        stage("negative controls")
        null = twin.DigitalTwin(hourly, lattice, site,
                                twin.TwinConfig(**controls.NULL_TWIN))
        out["controls"] = controls.run(t, null, lattice, threshold=threshold)
    if "misspecification" in which:
        stage("twin misspecification")
        out["misspecification"] = misspecification.run(
            site, hourly, nodes=8, threshold=threshold,
            log=lambda m: log(m))
    if "hardware" in which:
        stage("Mie-optics hardware simulation")
        from ..hardware.mie_twin import MieTwin
        mie = MieTwin(hourly, lattice, site, twin.TwinConfig(hygroscopic_b=0.0))
        out["hardware"] = hardware.run(t, mie, lattice, threshold=threshold)
    if "realdata" in which:
        stage("real SPS30 co-location data")
        prior = load(RESULTS_DIR)
        ratios = {}
        try:
            ratios = {"base_twin": prior["calibration"]["methods"]["humidity"]["mae"]["mean"]
                      / prior["calibration"]["methods"]["raw"]["mae"]["mean"],
                      "mie_twin": prior["hardware"]["calibration_mie"]["methods"]["humidity"]["mae"]["mean"]
                      / prior["hardware"]["calibration_mie"]["methods"]["raw"]["mae"]["mean"]}
        except KeyError:
            pass
        out["realdata"] = realdata.run(twin_ratios=ratios)
    if "inlet" in which:
        stage("coarse inlet loss")
        out["inlet"] = inlet.run(hourly, site, lattice, threshold=threshold)
    if "ood_gate" in which:
        stage("null-twin OOD Mahalanobis gate")
        null = twin.DigitalTwin(hourly, lattice, site,
                                twin.TwinConfig(**controls.NULL_TWIN))
        out["ood_gate"] = ood_gate.run(t, null, lattice, threshold=threshold)
    if "drift_monitor" in which:
        stage("drift monitor quarantine grid")
        out["drift_monitor"] = drift_monitor.run(
            hourly, site, lattice, threshold=threshold, log=log)
    if "multi_seed" in which:
        stage("multi-seed and untuned twin")
        out["multi_seed"] = multi_seed.run(
            list(seeds) if len(seeds) >= 10 else list(multi_seed.SEEDS),
            nodes=robustness_nodes, days=days, threshold=threshold, log=log)
    if "forecast_honesty" in which:
        stage("forecast honesty (diurnal + recalibrated conformal)")
        out["forecast_honesty"] = forecast_honesty.run(
            t, lattice, threshold=threshold)
    if "pooled_colocation" in which:
        stage("pooled co-location datasets")
        out["pooled_colocation"] = pooled_colocation.run()
    if "fleet_faults" in which:
        stage("fleet fault effects")
        from . import fleet_faults
        out["fleet_faults"] = fleet_faults.run(hourly, site)
    if "detector_robustness" in which:
        stage("fault detector robustness")
        from . import detector_robustness
        out["detector_robustness"] = detector_robustness.run(hourly, site)
    if "arrival_model" in which:
        stage("arrival model and live clock")
        from . import arrival_model
        out["arrival_model"] = arrival_model.run(hourly, site)
    if "reconciliation" in which:
        stage("dispatch reconciliation")
        from . import reconciliation
        prior = load(RESULTS_DIR)
        out["reconciliation"] = reconciliation.run(hourly, site, committed=prior.get("fleet_faults"))
    out["provenance"]["seconds"] = round(time.monotonic() - started, 1)
    return out


def write(results: dict[str, object], directory: Path = RESULTS_DIR) -> list[Path]:
    study_dir = directory / "study"
    study_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for key, body in results.items():
        path = study_dir / f"{key}.json"
        path.write_text(json.dumps(body, indent=2, sort_keys=True, default=str) + "\n",
                        encoding="utf-8")
        written.append(path)
    md = directory / "STUDY.md"
    # Rendered from what was just written, not from the in-memory dict: JSON is
    # stored with sorted keys, and the report must be a pure function of the
    # committed files or it cannot be regenerated from them.
    md.write_text(render(load(directory)), encoding="utf-8")
    written.append(md)
    return written


def write_manifest(manifest: dict, studies: Sequence[str],
                   directory: Path = RESULTS_DIR) -> Path:
    """Record which command and code produced each study. A partial run
    replaces only the entries for the studies it reran."""
    path = directory / "study" / "manifest.json"
    runs: dict = {}
    if path.exists():
        runs = json.loads(path.read_text(encoding="utf-8")).get("runs", {})
    for name in studies:
        runs[name] = manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def load(directory: Path = RESULTS_DIR) -> dict[str, object]:
    """The studies previously written to `results/study/`."""
    study_dir = directory / "study"
    out: dict[str, object] = {}
    for key in ("provenance", *STUDIES):
        path = study_dir / f"{key}.json"
        if path.exists():
            out[key] = json.loads(path.read_text(encoding="utf-8"))
    return out


def render(r: dict[str, object]) -> str:
    L: list[str] = []
    add = L.append
    p = r["provenance"]
    add("# Studies")
    add("")
    add("Generated by `python -m setu study`. Every number comes from the digital "
        "twin over the real background window below, so each is a statement about "
        "the pipeline's logic against known ground truth. None is a field "
        "measurement. Intervals are 95% bootstrap intervals over *nodes* (or "
        "*seeds*), the unit that is actually independent; hours are not.")
    add("")
    add(f"- Window: {p['window'][0]} to {p['window'][1]}, input fingerprint "
        f"`{p['fingerprint']}`")
    add(f"- {p['nodes']} instrumented nodes, action level {p['threshold_ugm3']:g} ug/m3")
    add("")

    if "calibration" in r:
        c = r["calibration"]
        add("## 1. Does the calibration generalise forward in time?")
        add("")
        add(f"Expanding-window folds ({c['folds']} per node, {len(c['nodes'])} nodes; "
            "dead benches excluded because they are quarantined, not calibrated). "
            "Each fold fits on the past and scores the next block.")
        add("")
        add("| Method | MAE ug/m3 | R^2 | Bias | Meets EPA targets |")
        add("| --- | --- | --- | --- | --- |")
        for m in calibration_cv.METHODS:
            if m not in c["methods"]:
                continue
            x = c["methods"][m]
            add(f"| {m} | {_ci(x['mae'])} | {_ci(x['r2'])} | {_ci(x['bias'])} | "
                f"{_f(100 * x['epa_all']['mean'], 0)}% |")
        add("")
        add("EPA targets (U.S. EPA, 2021, EPA/600/R-20/280): R^2 >= 0.70, slope 1.0 +/- 0.35, "
            "intercept within +/-5 ug/m3, RMSE <= 7 ug/m3 or NRMSE <= 30%. Applied "
            "to algorithm output against twin truth; this is not an instrument "
            "certification.")
        add("")
        add("Paired MAE difference (boosted minus alternative; negative favours the "
            "boosted model):")
        add("")
        for k, v in c["contrasts"].items():
            verdict = ("boosted better" if v["ci_high"] < 0 else
                       "boosted worse" if v["ci_low"] > 0 else "not distinguishable")
            add(f"- {k.replace('_', ' ')}: {v['mean']:+.2f} ({v['ci_low']:+.2f} to "
                f"{v['ci_high']:+.2f}), {verdict}; {_test(v)}")
        cov = c["methods"].get("boosted", {}).get("coverage")
        if cov:
            add(f"- 10th-90th interval coverage out of sample: {_ci(cov, 3)} "
                "against 0.80 nominal")
        add("")
        add("**Read the boosted row with care.** It is fitted per node against that "
            "node's own reference, and the twin's sensor model (gain, offset, "
            "humidity growth, 3% noise) is close to a deterministic function of the "
            "truth it is scored against, so a flexible model can nearly invert it. "
            "A mean error of a few tenths of a ug/m3 and a 100% EPA pass rate are "
            "what recovering a known transformation looks like; they are an upper "
            "bound, not a forecast of what a real unit will do. The result that "
            "bounds scalability is the *transfer* figure in `VALIDATION.md` (a node "
            "calibrated without ever seeing a reference), and the ordering of the "
            "four methods is the finding here, not the absolute error.")
        add("")

    if "attribution" in r:
        a = r["attribution"]
        add("## 2. What does each input buy, and what must the classifier beat?")
        add("")
        add(f"{len(a['classes'])} source classes (chance {a['chance']:.2f}), chronological "
            f"split, {a['test_hours']:,} scored hours. Removed inputs are held at zero.")
        add("")
        add("Accuracy here is the argmax over the *named sources only*, on hours the "
            "twin labelled with one. The headline in `VALIDATION.md` lets the "
            "classifier also choose the reject classes (background, mixed), which "
            "counts as wrong on those hours, so it is lower and answers a "
            "different question. Do not compare the two numbers; compare the rows "
            "of this table with each other.")
        add("")
        add("| Variant | Accuracy | Balanced acc. | Macro-F1 | Accuracy over nodes |")
        add("| --- | --- | --- | --- | --- |")
        for name, v in a["variants"].items():
            add(f"| {name.replace('_', ' ')} | {v['accuracy']:.3f} | "
                f"{v['balanced_accuracy']:.3f} | {v['macro_f1']:.3f} | "
                f"{_ci(v['accuracy_by_node'], 3)} |")
        add("")
        rule = a["variants"]["fixed_threshold_rule"]["rule"]
        add(f"The fixed rule flags road dust when the coarse share is at least "
            f"{rule['threshold']:.2f}, otherwise says `{rule['fallback']}`; its threshold "
            "was tuned on the training period to favour it.")
        add("")
        add("Per-node paired gain of the full classifier over each alternative:")
        add("")
        for k, v in a["contrasts"].items():
            verdict = ("full better" if v["ci_low"] > 0 else
                       "full worse" if v["ci_high"] < 0 else "not distinguishable")
            add(f"- {k.replace('_', ' ')}: {v['accuracy_gain']:+.3f} "
                f"({v['ci_low']:+.3f} to {v['ci_high']:+.3f}), {verdict}; {_test(v)}")
        worse = [k for k, v in a["contrasts"].items() if v["ci_high"] < 0]
        if worse:
            add("")
            add("Where the full model is *worse* than a reduced one, the extra input "
                "hurts out of sample (it fits the training period's timing and the "
                "test period does not repeat it). That is reported, not tuned away: "
                f"{', '.join(w.replace('full_minus_', '') for w in worse)}.")
        add("")

    if "sensitivity" in r:
        s = r["sensitivity"]
        add("## 3. How much of the response result is a setting rather than the data?")
        add("")
        add(f"{s['nodes']} nodes, {s['hours']:,} hours each. Shipped value in bold.")
        add("")
        for axis, rows in s["axes"].items():
            if axis == "half_life_scale":
                continue
            add(f"**{axis.replace('_', ' ')}**")
            add("")
            add("| Value | Dispatches | Per node-day | Suppressed |")
            add("| --- | --- | --- | --- |")
            for row in rows:
                v = f"**{row['value']}**" if row["shipped"] else str(row["value"])
                add(f"| {v} | {row['dispatches']:,} | {row['dispatches_per_node_day']:.3f} "
                    f"| {row['suppressed']:,} |")
            add("")
        add("**Half-life scale: triggered-versus-roster coverage gain at equal cost**")
        add("")
        levers = sorted({k for row in s["axes"]["half_life_scale"] for k in row["levers"]})
        add("| Scale | " + " | ".join(levers) + " |")
        add("| --- | " + " | ".join("---" for _ in levers) + " |")
        for row in s["axes"]["half_life_scale"]:
            label = f"**x{row['scale']:g}**" if row["shipped"] else f"x{row['scale']:g}"
            add(f"| {label} | " + " | ".join(
                f"{row['levers'][k]['gain']:+.2f}" if k in row["levers"] else "n/a"
                for k in levers) + " |")
        add("")
        for note in s["findings"]:
            add(f"- {note}")
        add("")

    if "robustness" in r:
        b = r["robustness"]
        add("## 4. Do the headline numbers survive a different twin draw?")
        add("")
        add(f"{len(b['seeds'])} seeds, {b['nodes']} nodes each. Interval is a bootstrap "
            "over seeds; range is the observed minimum to maximum.")
        add("")
        add("| Metric | Mean (95% CI) | Range |")
        add("| --- | --- | --- |")
        for name, s in b["metrics"].items():
            add(f"| {name.replace('_', ' ')} | {_ci(s, 3)} | "
                f"{_f(s['min'], 3)} to {_f(s['max'], 3)} |")
        add("")
        for name, ok in b["forecast_skill_positive_in_every_seed"].items():
            add(f"- {name.replace('_', ' ')} is "
                f"{'positive in every seed' if ok else 'not positive in every seed'}")
        add("")

    if "controls" in r:
        c = r["controls"]
        add("## 5. What does it do when there is nothing to find?")
        add("")
        add("Negative controls registered as X005 before they ran. A control that "
            "fails is reported as failed.")
        add("")
        h1, h2 = c["H1_permuted_labels"], c["H2_null_twin_named_share"]
        h3, h4 = c["H3_null_twin_dispatches"], c["H4_shuffled_inputs"]
        add("| Control | Result | Registered bound | Verdict |")
        add("| --- | --- | --- | --- |")
        add(f"| H1 permuted training labels | accuracy {_ci(h1['accuracy'], 3)} | "
            f"<= {h1['bound']:.2f} (chance {c['chance']:.2f} + 0.05) | "
            f"{'within bound on the mean' if h1['mean_within_bound'] else 'EXCEEDS bound'}"
            f"{'' if h1['ci_upper_within_bound'] else '; interval upper end exceeds it'} |")
        add(f"| H2 null twin: share of node-hours with a source named | "
            f"{100 * h2['share']:.1f}% of {h2['node_hours']:,} | < 20% | "
            f"{'within bound' if h2['within_bound'] else 'FAILS'} |")
        add(f"| H3 null twin: coarse-source dispatches | {h3['coarse_source_dispatches']} "
            f"of {h3['total']} dispatches | 0 | "
            f"{'within bound' if h3['within_bound'] else 'FAILS'} |")
        add(f"| H4 inputs shuffled within node | accuracy {_ci(h4['accuracy'], 3)} "
            f"against {_ci(h4['unshuffled'], 3)} unshuffled | loss > 0.05 | "
            f"{'within bound' if h4['within_bound'] else 'FAILS'} (loss {h4['loss']:.3f}) |")
        add("")
        add(f"The null twin's own ground truth is {c['null_twin_label_shares']}: "
            "nothing was injected. Sources the classifier nevertheless named: "
            f"{h2['named_by_source']}. On held-out hours the real twin labelled "
            "regional background, the same classifier names a source on "
            f"{100 * c['reference_named_share_on_real_background_hours']:.1f}%. "
            f"Dispatches on the null twin by attributed source: {h3['by_source']}.")
        add("")
        for name, t in c["tests"].items():
            add(f"- {name.replace('_', ' ')}: {_test({**t, 'test': 'paired sign-flip (' + t['method'] + ')', 'unit': 'node', 'clusters': t['n'], 'p_floor': t['floor'], 'holm_family': t['family_size'], 'significant_after_holm': t['reject_holm']})}")
        add("")

    if "misspecification" in r:
        m = r["misspecification"]
        add("## 6. Which conclusions survive the twin being wrong about the sensor?")
        add("")
        add(f"One twin parameter perturbed at a time (registered as X006), "
            f"{m['nodes']} nodes, seeds {m['seeds']}; the pipeline keeps its assumed "
            "values (b = 0.20 in the humidity correction). Values are means over "
            "seeds; the bracket is the bootstrap interval over seeds, which with "
            "three seeds is coarse.")
        add("")
        add("| Parameter | Value | MAE raw | MAE humidity | MAE linear | MAE boosted | Classifier accuracy | Dispatches |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in m["settings"]:
            mt = row["metrics"]
            value = "default" if row["value"] is None else f"{row['value']:g}"
            add(f"| {row['parameter']} | {value} | "
                + " | ".join(_ci(mt[k], 2) for k in ("mae_raw", "mae_humidity", "mae_linear", "mae_boosted"))
                + f" | {_ci(mt['attribution_accuracy'], 3)} | {_ci(mt['dispatches'], 0)} |")
        add("")
        add(f"The ordering raw > humidity > linear > boosted by MAE "
            f"{'holds' if m['ordering_holds_everywhere'] else 'does NOT hold'} at every setting.")
        add("")
    if "hardware" in r:
        h = r["hardware"]
        add("## 7. Does it survive a sensor with a physical error model?")
        add("")
        add("Registered as X007. The same nodes, sources, weather and failures run "
            "through a Mie-scattering optical counter (PSL-calibrated, kappa-Koehler "
            "growth, composition-dependent refractive index). Optical parameters are "
            "assumptions, not manufacturer data.")
        add("")
        add("| Method | MAE base twin | MAE Mie twin | Ratio |")
        add("| --- | --- | --- | --- |")
        for m in calibration_cv.METHODS:
            ci, cm = h["calibration_ideal"]["methods"][m]["mae"], h["calibration_mie"]["methods"][m]["mae"]
            add(f"| {m} | {_ci(ci)} | {_ci(cm)} | {h['mae_ratio_mie_over_ideal'][m]:.2f} |")
        add("")
        add("Paired MAE contrasts on the Mie twin:")
        add("")
        for k, v in h["calibration_mie"]["contrasts"].items():
            verdict = ("boosted better" if v["ci_high"] < 0 else
                       "boosted worse" if v["ci_low"] > 0 else "not distinguishable")
            add(f"- {k.replace('_', ' ')}: {v['mean']:+.2f} ({v['ci_low']:+.2f} to {v['ci_high']:+.2f}), {verdict}; {_test(v)}")
        add("")
        ct = h["classifier_transfer"]
        add(f"Classifier accuracy over nodes: trained on the base twin and scored on the Mie "
            f"twin {_ci(ct['trained_on_ideal_scored_on_mie'], 3)}; trained and scored on the "
            f"Mie twin {_ci(ct['trained_on_mie_scored_on_mie'], 3)}; loss {ct['accuracy_loss']:.3f}; "
            f"{_test(ct['test'])}.")
        add("")
        add("Ablation on the Mie twin (trained and scored on it):")
        add("")
        for k, v in h["attribution_mie"]["contrasts"].items():
            verdict = ("full better" if v["ci_low"] > 0 else
                       "full worse" if v["ci_high"] < 0 else "not distinguishable")
            add(f"- {k.replace('_', ' ')}: {v['accuracy_gain']:+.3f} ({v['ci_low']:+.3f} to {v['ci_high']:+.3f}), {verdict}; {_test(v)}")
        add("")

    if "realdata" in r:
        d = r["realdata"]
        add("## 8. Real SPS30 sensors against a reference monitor")
        add("")
        add(f"Registered as X008. Dataset: five Sensirion SPS30 units and a regional agency's "
            f"reference monitor in Turin, Italy, 2022 (doi:{d['dataset']['doi']}, "
            f"{d['dataset']['license']}); files pinned by SHA-256. PM2.5 mass, relative humidity "
            "and temperature only, so this tests the calibration layer and nothing about "
            "attribution or response. Whether the units were physically co-located with the "
            "reference is not stated in the data; poor agreement may partly reflect separation.")
        add("")
        add("| Sensor | Hours | Ref. mean | Lag (h) | MAE raw | MAE humidity | MAE linear | MAE boosted | Linear meets EPA |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for sid, s_ in d["sensors"].items():
            m = s_["mae"]
            ok = s_["pooled_epa"].get("linear", {}).get("meets", {}).get("all", False)
            add(f"| {sid} | {s_['hours']} | {s_['reference_mean_ugm3']:.1f} | {s_['lag_hours']:+d} | "
                f"{m['raw']:.1f} | {m['humidity']:.1f} | {m['linear']:.1f} | {m['boosted']:.1f} | "
                f"{'yes' if ok else 'no'} |")
        add("")
        add("Paired MAE contrasts over sensors (negative favours the first term):")
        add("")
        for name, c in d["contrasts"].items():
            add(f"- {name.replace('_', ' ')}: {c['estimate']:+.2f} ug/m3; {_test(c)}")
        add("")
        add(f"The humidity-only correction lowered MAE on {d['humidity_lowers_mae_sensors']} of 5 "
            f"sensors. Its MAE as a share of raw MAE is {d['humidity_over_raw_mae_ratio']:.2f} here, "
            f"against {d['twin_ratios'].get('mie_twin', float('nan')):.2f} on the Mie twin and "
            f"{d['twin_ratios'].get('base_twin', float('nan')):.2f} on the base twin. The linear "
            f"model met the EPA targets on {d['linear_meets_epa_sensors']} of 5 sensors; the boosted "
            f"model's MAE was {d['boosted_over_linear_mae']:.2f} times the linear model's. With five "
            "sensors the exact sign-flip test cannot return a p-value below 1/16, so no contrast "
            "here can survive a Holm family of three.")
        add("")

    if "inlet" in r:
        d = r["inlet"]
        add("## 9. What if the sensor loses coarse particles?")
        add("")
        add(f"Registered as X009. An inlet transmission {d['inlet_form']} (k = {d['k']:g}) at d50 of "
            f"{', '.join(f'{x:g}' for x in d['d50_um'])} um, against no loss, on the same Mie-counter twin. "
            "The curve and the grid are assumptions, not measurements of any instrument.")
        add("")
        add("| d50 (um) | Coarse reading kept (R) | Boosted MAE change | Classifier loss (vs trained on it) | Coarse-source recall fall | Size-fraction gain shrinkage |")
        add("| --- | --- | --- | --- | --- | --- |")
        for key, s_ in d["settings"].items():
            add(f"| {key} | {s_['coarse_retention']['R']:.2f} | {100 * s_['boosted_mae_change']:+.1f}% | "
                f"{s_['classifier']['accuracy_loss']:+.3f} | {s_['coarse_recall']['fall']:+.3f} | "
                f"{s_['ablation']['gain_shrinkage']:+.3f} |")
        add("")
        lo = d["lossless"]
        add(f"Without loss: boosted MAE {lo['boosted_mae']:.2f} ug/m3, classifier accuracy "
            f"{_ci(lo['classifier_accuracy'], 3)}, coarse-source recall {lo['coarse_recall']:.3f}, "
            f"size-fraction gain {lo['ablation_gain_mean']:+.3f}.")
        add("")
        for key, s_ in d["settings"].items():
            t, a = s_["classifier"]["test"], s_["ablation"]["test"]
            def fmt(x):
                return "no test" if x["p"] is None else (
                    f"paired sign-flip ({x['method']}) over {x['n']} nodes, p = {x['p']:.3g} (floor {x['floor']:.2g})")
            add(f"- d50 {key}: classifier loss {fmt(t)}; gain shrinkage {fmt(a)}")
        add("")

    if "ood_gate" in r:
        d = r["ood_gate"]
        add("## 10. Does an OOD Mahalanobis gate keep the classifier quiet on a null twin?")
        add("")
        add(f"Registered as X010. Class-conditional Mahalanobis gate at the "
            f"{d['ood_percentile']:g}th percentile of each class's training cloud "
            f"(default off). {d['nodes']} nodes.")
        add("")
        u = d["x005_baseline_ungated"]
        add(f"Ungated X005 re-check: named share {u['H2_null_twin_named_share']['share']:.3f} "
            f"(bound {u['H2_null_twin_named_share']['bound']}), coarse dispatches "
            f"{u['H3_null_twin_dispatches']['coarse_source_dispatches']} "
            f"(bound 0).")
        add("")
        h1, h2, h3, h4 = (d["H1_gated_named_share"], d["H2_gated_coarse_dispatches"],
                          d["H3_id_accuracy_loss"], d["H4_humidity_decorrelation"])
        add(f"Gated named share {h1['share']:.3f} (within bound: {h1['within_bound']}); "
            f"gated coarse dispatches {h2['coarse_source_dispatches']} "
            f"(within bound: {h2['within_bound']}).")
        add(f"ID accuracy via attribute(): ungated {_ci(h3['ungated_attr_accuracy'], 3)}, "
            f"gated {_ci(h3['gated_attr_accuracy'], 3)}, loss {h3['loss']:.3f} "
            f"(bound {h3['bound']}, within: {h3['within_bound']}).")
        add(f"Humidity decorrelation: secondary null-twin share "
            f"{h4['secondary_named_share_baseline']:.3f} → "
            f"{h4['secondary_named_share_decorrelated']:.3f} "
            f"(drop {h4['drop']:.3f}, bound {h4['bound']}, within: {h4['within_bound']}).")
        add("")

    if "drift_monitor" in r:
        d = r["drift_monitor"]
        s = d["selected"]
        add("## 11. Can the drift monitor separate twin gain-drift from clean nodes?")
        add("")
        add(f"Registered as X011. Grid of {d['grid_size']} settings over modes "
            f"{', '.join(d['modes'])}, {len(d['seeds'])} twin seeds. "
            f"Settings meeting sens≥0.75 and spec≥0.90: {d['n_meeting_h1']}.")
        add("")
        add(f"Selected: mode {s['mode']}, allowance {s['allowance']}, interval "
            f"{s['interval']}, warm_up {s['warm_up']}, min_alarms {s['min_alarms']}; "
            f"mean sens {s['sensitivity_mean']:.3f}, mean spec {s['specificity_mean']:.3f}, "
            f"mean TTD {s['ttd_hours_mean']} h.")
        add(f"H1 within bound: {d['H1_setting_exists']['within_bound']}; "
            f"H2 TTD within bound: {d['H2_ttd']['within_bound']}; "
            f"H3 synthetic clean within bound: {d['H3_synthetic_clean']['within_bound']}.")
        add("")

    if "multi_seed" in r:
        d = r["multi_seed"]
        add("## 12. Ten twin seeds, and the untuned twin")
        add("")
        add(f"Registered as X012. {len(d['seeds'])} seeds, {d['nodes']} nodes each. "
            "Tuned = TwinConfig defaults; untuned = pre-apportionment injection rates.")
        add("")
        add("| Metric | Tuned mean (CI) | Untuned mean (CI) |")
        add("| --- | --- | --- |")
        for key in ("attribution_accuracy", "calibration_mae_after",
                    "calibration_mae_before", "dispatches", "nodes_quarantined"):
            t_, u_ = d["tuned"]["metrics"][key], d["untuned"]["metrics"][key]
            add(f"| {key.replace('_', ' ')} | {_ci(t_, 3)} | {_ci(u_, 3)} |")
        add("")
        h1, h4 = d["H1_attribution_above_chance"], d["H4_attribution_close_tuned_vs_untuned"]
        add(f"Attribution accuracy tuned {_ci(d['tuned']['metrics']['attribution_accuracy'], 3)} "
            f"(chance excluded: {h1['within_bound']}); untuned mean {h4['untuned_mean']:.3f} "
            f"(abs diff {h4['abs_diff']:.3f}, bound {h4['bound']}, within: {h4['within_bound']}).")
        outside = d["H3_untuned_shares_outside_band"]["outside"]
        add(f"Untuned label shares outside published bands: "
            f"{', '.join(outside) if outside else 'none'}.")
        add("")

    if "forecast_honesty" in r:
        d = r["forecast_honesty"]
        add("## 13. Forecast honesty: diurnal baseline and recalibrated conformal")
        add("")
        add("Registered as X013. Hour-of-day diurnal climatology; split conformal "
            f"on the recent half of each fold's calibration slice "
            f"(α = {d['method']['alpha']}). Skill is not tuned.")
        add("")
        add("| Horizon | Skill vs persistence | Skill vs diurnal | Coverage | Width |")
        add("| --- | --- | --- | --- | --- |")
        for h in ("1", "3", "6"):
            row = d["horizons"][h]
            add(f"| {h} h | {_f(row['skill_vs_persistence'], 3)} | "
                f"{_f(row['skill_vs_diurnal'], 3)} | "
                f"{_f(row['interval_coverage'], 3)} | "
                f"{_f(row['interval_width'], 2)} |")
        add("")
        h1, h2, h3 = (d["H1_skill_vs_persistence_positive"],
                      d["H2_skill_vs_diurnal_positive"],
                      d["H3_coverage_near_nominal"])
        add(f"H1 skill vs persistence positive: {h1['within_bound']}; "
            f"H2 skill vs diurnal positive: {h2['within_bound']}; "
            f"H3 coverage in [{h3['band'][0]:.2f}, {h3['band'][1]:.2f}]: "
            f"{h3['within_bound']}.")
        add("")

    if "pooled_colocation" in r:
        d = r["pooled_colocation"]
        add("## 14. Pooled co-location datasets")
        add("")
        add(f"Registered as X014. {d['n_units']} units across "
            f"{len(d['catalog'])} SHA-256-pinned Zenodo datasets; "
            f"{d['n_with_rh']} report RH. Indian open co-location series found: "
            f"{d['india_search']['found']}.")
        add("")
        add("| Unit | Family | Hours | MAE raw | MAE humidity | Helped |")
        add("| --- | --- | --- | --- | --- | --- |")
        for u in d["units"]:
            humid = u.get("mae_humidity")
            helped = (humid is not None and humid < u["mae_raw"])
            add(f"| {u['unit']} | {u['sensor_family']} | {u['hours']} | "
                f"{_f(u['mae_raw'], 2)} | {_f(humid, 2)} | {helped} |")
        add("")
        h1, h2, h3 = (d["H1_humidity_helps_majority"],
                      d["H2_sps_and_pms_each_helped"],
                      d["H3_ratio_nearer_mie"])
        add(f"H1 humidity helps majority: {h1['helped']}/{h1['with_rh']} "
            f"({h1['within_bound']}); H2 SPS and PMS each helped: "
            f"{h2['within_bound']}; H3 mean humidity/raw "
            f"{_f(h3['mean_humidity_over_raw'], 3)} nearer Mie "
            f"{h3['mie_ratio']}: {h3['within_bound']}.")
        add("")

    if "fleet_faults" in r:
        d = r["fleet_faults"]
        f = d["fleet"]
        add("## 15. What fleet faults do to the live cycle")
        add("")
        add(f"Registered as X015. {f['nodes']} simulated nodes, {f['hours']} h, a clean run "
            f"({f['clean_dispatches']} dispatches) against single-fault scenarios on victim "
            f"nodes {f['victims']}. The three placements per fault are replicates of the "
            "scenario, not a sample; every count is deterministic, so no statistic is reported.")
        add("")
        add("| Fault | Victim | Victim dispatches (clean) | D | Other nodes disturbed | Frames stored / distinct sent | Detector named |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for s_ in d["scenarios"]:
            named = ", ".join(sorted({x["fault"] for x in s_["findings"] if x["node"] == s_["victim"]})) or "none"
            add(f"| {s_['fault']} | {s_['victim']} | {s_['victim_dispatches']} ({s_['clean_dispatches']}) | "
                f"{s_['D']:.2f} | {', '.join(s_['disturbed_nodes']) or 'none'} | "
                f"{s_['ingest']['stored']} / {s_['ingest']['distinct_sent']} | {named} |")
        add("")
        h = d["hypotheses"]
        add(f"- Isolation (H1): {'holds' if h['H1_isolation']['holds'] else 'FAILS'} "
            f"{h['H1_isolation']['violations'] or ''}")
        add(f"- Readings-intact faults within 10% (H2): "
            f"{'holds' if h['H2_intact_readings_within_10pct']['holds'] else 'FAILS'}; "
            f"largest D {h['H2_intact_readings_within_10pct']['max_D']:.2f}")
        add(f"- Frozen vane changes nothing (H3): {'holds' if h['H3_stuck_vane_changes_nothing']['holds'] else 'FAILS'}")
        o = h["H4_late_burst_backfills_unmarked"]
        add(f"- Late burst backfills unmarked dispatches (H4): {'yes' if o['holds'] else 'no'} "
            f"({o['applicable_placements']} applicable placements; backfilled {o['backfilled_counts']}; "
            f"marked late {o['marked_late']})")
        add(f"- No frame lost (H5): {'holds' if h['H5_no_frame_lost']['holds'] else 'FAILS'}")
        det = h["H6_detector"]
        add(f"- Detector (H6): recall {det['recall']:.2f} over {det['placements']} placements, "
            f"{len(det['false_positives'])} false positive(s) {det['false_positives'] or ''}. "
            "The detector was written beside the generator, so this is a regression guard.")
        add("")

    if "detector_robustness" in r:
        d = r["detector_robustness"]
        h = d["hypotheses"]
        add("## 16. Fault detector after the reordered-delivery correction")
        add("")
        add(f"Registered as X016. Lag signal from quantile {d['fleet']['lag_quantile']:g} of the arrival "
            "gap. The generator, detector and study share an author, so this is a regression result. "
            "Counts are deterministic; no statistic is reported.")
        add("")
        h1, h2, h3 = (h["H1_reordered_delivery_unnamed"], h["H2_original_faults_no_regression"],
                      h["H3_untuned_variants"])
        add(f"- Reordered delivery (H1): {sum(1 for x in h1['findings_on_victim'] if not x)} of "
            f"{h1['placements']} placements unnamed; findings on victims {h1['findings_on_victim']}")
        add(f"- Original parameters (H2): {h2['hits']} of {h2['placements']} named, "
            f"{len(h2['false_positives'])} false positive(s) {h2['false_positives'] or ''}")
        add(f"- Untuned variants (H3): {h3['hits']} of {h3['variants']} named; missed {h3['missed'] or 'none'}")
        add("")
        add("| Variant | Parameters | Named on victim |")
        add("| --- | --- | --- |")
        for v in d["variants"]:
            add(f"| {v['fault']} | {v['params']} | {', '.join(v['named']) or 'none'} |")
        add("")

    if "arrival_model" in r:
        d = r["arrival_model"]
        h = d["hypotheses"]
        add("## 17. Skewed clocks under a realistic arrival model")
        add("")
        add(f"Registered as X017. Arrival time {d['fleet']['arrival']}; server clock {d['fleet']['clock']}. "
            "Detection counts are regression results (generator, detector and study share an author); "
            "no statistic is reported.")
        add("")
        add("| Clock skew (min) | Frames sent | Stored | Stored share | Named on victim |")
        add("| --- | --- | --- | --- | --- |")
        for s_ in d["skew"]:
            add(f"| {s_['skew_minutes']:+g} | {s_['sent']} | {s_['stored']} | "
                f"{100 * s_['stored_fraction']:.1f}% | {', '.join(s_['named']) or 'none'} |")
        add("")
        h1, h2, h3, h4 = (h["H1_lag_signal_names_stored_skews"], h["H2_far_ahead_node_vanishes"],
                          h["H3_quantile_separates_reordering"], h["H4_no_regression_no_false_positive"])
        add(f"- Skews with enough stored frames that were named (H1): {h1['named']} of {h1['eligible']}")
        add(f"- Stored share at +15 and +8 minutes (H2): {100 * h2['stored_fraction_plus15']:.1f}% and "
            f"{100 * h2['stored_fraction_plus8']:.1f}%")
        add(f"- Reordered victims named: 10th percentile {h3['named_by_q10']} of 3; median as clock skew "
            f"{h3['named_by_median_as_skew']} of 3 (H3)")
        add(f"- X015 parameters (H4): {h4['hits']} of {h4['placements']} named, "
            f"{len(h4['false_positives'])} false positive(s) {h4['false_positives'] or ''}")
        add("")

    if "reconciliation" in r:
        d = r["reconciliation"]
        h = d["hypotheses"]
        add("## 18. Reconciling dispatches when late data arrive")
        add("")
        add(f"Registered as X018. The outage scenario of X015 run through two cycles, with "
            f"reconciliation (late after {d['fleet']['late_after_hours']:g} h; supersede a stale pending "
            "dispatch, never delete; never supersede an approved one). Counts only; no statistic.")
        add("")
        add("| Victim | Healthy nodes disturbed | Issued before burst, not in clean run | Superseded | Audit events |")
        add("| --- | --- | --- | --- | --- |")
        for o in d["outage"]:
            add(f"| {o['victim']} | {', '.join(o['disturbed_nodes']) or 'none'} | {len(o['t1_not_in_clean'])} | "
                f"{len(o['superseded'])} | {o['audit_events']} |")
        add("")
        add(f"- Healthy nodes match the clean run (H1): {'yes' if h['H1_healthy_nodes_match_clean']['holds'] else 'NO'} "
            f"{h['H1_healthy_nodes_match_clean']['disturbed'] or ''}")
        add(f"- Superseded, kept, linked and audited (H2): {'yes' if h['H2_supersede_not_delete']['holds'] else 'NO'}")
        l3 = h["H3_late_flag_and_no_notice"]
        add(f"- Late flag and no notification (H3): {'yes' if l3['holds'] else 'NO'} "
            f"({l3['late']} late of {l3['dispatches_checked']} checked; wrong {l3['wrong'] or 'none'})")
        l4 = h["H4_single_cycle_unchanged"]
        add(f"- Single-cycle scenarios unchanged from X015 (H4): {'yes' if l4['holds'] else 'NO'} "
            f"({l4['scenarios']} scenarios; differences {l4['differences'] or 'none'})")
        l5 = h["H5_approved_survives"]
        add(f"- Approved dispatch survives (H5): {'yes' if l5['holds'] else 'NO'} {l5['case'] or ''}")
        add("")

    return "\n".join(L) + "\n"
