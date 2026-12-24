"""Machine-readable tables from the committed study results.

CSV, one file per table, written with fixed column order, fixed float
formatting and sorted rows, so regenerating them from unchanged JSON is a
byte-identical no-op and a diff means a number moved.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _csv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for row in rows:
        w.writerow([_fmt(c) for c in row])
    return buf.getvalue()


def _ci(s: Mapping[str, Any]) -> list[Any]:
    return [s.get("mean"), s.get("ci_low"), s.get("ci_high"), s.get("n")]


def build(results: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    cal = results.get("calibration")
    if cal:
        rows = []
        for method, m in cal["methods"].items():
            for metric in ("mae", "r2", "bias", "epa_all"):
                if metric in m:
                    rows.append([method, metric, *_ci(m[metric])])
        out["calibration_methods.csv"] = _csv(
            ["method", "metric", "mean", "ci_low", "ci_high", "nodes"], rows)
    contrasts: list[list[Any]] = []
    for study, key in (("calibration", "contrasts"), ("attribution", "contrasts")):
        block = results.get(study)
        if not block:
            continue
        for name, c in sorted(block[key].items()):
            est = c.get("mean", c.get("accuracy_gain"))
            contrasts.append([study, name, est, c["ci_low"], c["ci_high"],
                              c.get("unit"), c.get("clusters"), c.get("test"),
                              c.get("p"), c.get("p_floor"), c.get("p_holm"),
                              c.get("holm_family"), c.get("significant_after_holm")])
    if contrasts:
        out["contrasts.csv"] = _csv(
            ["study", "contrast", "estimate", "ci_low", "ci_high", "unit", "clusters",
             "test", "p", "p_floor", "p_holm", "holm_family", "significant_after_holm"],
            contrasts)
    att = results.get("attribution")
    if att:
        out["attribution_variants.csv"] = _csv(
            ["variant", "accuracy", "balanced_accuracy", "macro_f1", "scored_hours"],
            [[k, v["accuracy"], v["balanced_accuracy"], v["macro_f1"], v["scored_hours"]]
             for k, v in att["variants"].items()])
    sens = results.get("sensitivity")
    if sens:
        rows = []
        for axis, items in sens["axes"].items():
            if axis == "half_life_scale":
                for row in items:
                    for lever, v in sorted(row["levers"].items()):
                        rows.append([axis, row["scale"], row["shipped"], lever,
                                     v["gain"], "", ""])
            else:
                for row in items:
                    rows.append([axis, row["value"], row["shipped"], "",
                                 row["dispatches"], row["dispatches_per_node_day"],
                                 row["suppressed"]])
        out["sensitivity.csv"] = _csv(
            ["axis", "value", "shipped", "lever", "dispatches_or_gain",
             "per_node_day", "suppressed"], rows)
    rob = results.get("robustness")
    if rob:
        out["robustness.csv"] = _csv(
            ["metric", "mean", "ci_low", "ci_high", "min", "max", "seeds"],
            [[k, v["mean"], v["ci_low"], v["ci_high"], v["min"], v["max"], v["n"]]
             for k, v in sorted(rob["metrics"].items())])
    ctl = results.get("controls")
    if ctl:
        h1, h2 = ctl["H1_permuted_labels"], ctl["H2_null_twin_named_share"]
        h3, h4 = ctl["H3_null_twin_dispatches"], ctl["H4_shuffled_inputs"]
        out["controls.csv"] = _csv(
            ["control", "value", "bound", "within_bound"],
            [["H1_permuted_label_accuracy", h1["accuracy"]["mean"], h1["bound"], h1["mean_within_bound"]],
             ["H2_null_twin_named_share", h2["share"], h2["bound"], h2["within_bound"]],
             ["H3_null_twin_coarse_dispatches", h3["coarse_source_dispatches"], 0, h3["within_bound"]],
             ["H4_accuracy_loss_when_shuffled", h4["loss"], 0.05, h4["within_bound"]]])
    mis = results.get("misspecification")
    if mis:
        rows = []
        for s in mis["settings"]:
            m = s["metrics"]
            rows.append([s["parameter"], s["value"]] + [
                m[k]["mean"] for k in ("mae_raw", "mae_humidity", "mae_linear",
                                       "mae_boosted", "attribution_accuracy", "dispatches")])
        out["misspecification.csv"] = _csv(
            ["parameter", "value", "mae_raw", "mae_humidity", "mae_linear",
             "mae_boosted", "attribution_accuracy", "dispatches"], rows)
    hw = results.get("hardware")
    if hw:
        rows = []
        for method in hw["mae_ratio_mie_over_ideal"]:
            a = hw["calibration_ideal"]["methods"][method]["mae"]
            b = hw["calibration_mie"]["methods"][method]["mae"]
            rows.append([method, a["mean"], b["mean"], hw["mae_ratio_mie_over_ideal"][method]])
        out["hardware_calibration.csv"] = _csv(
            ["method", "mae_base_twin", "mae_mie_twin", "ratio"], rows)
        ct = hw["classifier_transfer"]
        out["hardware_classifier.csv"] = _csv(
            ["training_twin", "scoring_twin", "accuracy_mean", "ci_low", "ci_high", "nodes"],
            [["base", "mie", *_ci(ct["trained_on_ideal_scored_on_mie"])],
             ["mie", "mie", *_ci(ct["trained_on_mie_scored_on_mie"])]])
    inl = results.get("inlet")
    if inl:
        rows = [["none", None, inl["lossless"]["boosted_mae"], None,
                 inl["lossless"]["classifier_accuracy"]["mean"], inl["lossless"]["coarse_recall"],
                 inl["lossless"]["ablation_gain_mean"]]]
        for key, s_ in inl["settings"].items():
            rows.append([key, s_["coarse_retention"]["R"], s_["boosted_mae"], s_["boosted_mae_change"],
                         s_["classifier"]["trained_on_this_sensor"]["mean"],
                         s_["coarse_recall"]["trained_without_loss_scored_here"],
                         s_["ablation"]["lossless_gain_mean"] - s_["ablation"]["gain_shrinkage"]])
        out["inlet_loss.csv"] = _csv(
            ["d50_um", "coarse_reading_kept", "boosted_mae", "boosted_mae_change",
             "classifier_accuracy_trained_here", "coarse_recall_trained_without_loss",
             "size_fraction_gain"], rows)
    og = results.get("ood_gate")
    if og:
        u = og["x005_baseline_ungated"]
        out["ood_gate.csv"] = _csv(
            ["hypothesis", "value", "bound", "within_bound"],
            [["ungated_named_share", u["H2_null_twin_named_share"]["share"],
              u["H2_null_twin_named_share"]["bound"],
              u["H2_null_twin_named_share"]["within_bound"]],
             ["H1_gated_named_share", og["H1_gated_named_share"]["share"],
              og["H1_gated_named_share"]["bound"],
              og["H1_gated_named_share"]["within_bound"]],
             ["H2_gated_coarse_dispatches",
              og["H2_gated_coarse_dispatches"]["coarse_source_dispatches"], 0,
              og["H2_gated_coarse_dispatches"]["within_bound"]],
             ["H3_id_accuracy_loss", og["H3_id_accuracy_loss"]["loss"],
              og["H3_id_accuracy_loss"]["bound"],
              og["H3_id_accuracy_loss"]["within_bound"]],
             ["H4_secondary_share_drop", og["H4_humidity_decorrelation"]["drop"],
              og["H4_humidity_decorrelation"]["bound"],
              og["H4_humidity_decorrelation"]["within_bound"]]])
    ff = results.get("fleet_faults")
    if ff:
        out["fleet_faults.csv"] = _csv(
            ["fault", "victim", "victim_dispatches", "clean_dispatches", "D",
             "other_nodes_disturbed", "frames_stored", "frames_distinct_sent", "detector_named"],
            [[s["fault"], s["victim"], s["victim_dispatches"], s["clean_dispatches"], s["D"],
              len(s["disturbed_nodes"]), s["ingest"]["stored"], s["ingest"]["distinct_sent"],
              ";".join(sorted({f["fault"] for f in s["findings"] if f["node"] == s["victim"]}))]
             for s in ff["scenarios"]])
    dr = results.get("detector_robustness")
    if dr:
        rows = [[s["fault"], "x015", "", ";".join(s["named"]), s["victim"]] for s in dr["original_parameters"]]
        rows += [[v["fault"], "variant", json.dumps(v["params"], sort_keys=True), ";".join(v["named"]), v["victim"]]
                 for v in dr["variants"]]
        out["detector_robustness.csv"] = _csv(["fault", "set", "parameters", "named_on_victim", "victim"], rows)
    am = results.get("arrival_model")
    if am:
        out["arrival_model_skew.csv"] = _csv(
            ["skew_minutes", "frames_sent", "frames_stored", "stored_fraction", "named_on_victim"],
            [[r["skew_minutes"], r["sent"], r["stored"], r["stored_fraction"], ";".join(r["named"])]
             for r in am["skew"]])
    rc = results.get("reconciliation")
    if rc:
        out["reconciliation_outage.csv"] = _csv(
            ["victim", "healthy_nodes_disturbed", "issued_before_burst_not_in_clean", "superseded",
             "unreplaced", "audit_events"],
            [[o["victim"], len(o["disturbed_nodes"]), len(o["t1_not_in_clean"]), len(o["superseded"]),
              len(o["unreplaced"]), o["audit_events"]] for o in rc["outage"]])
    rd = results.get("realdata")
    if rd:
        out["realdata_sensors.csv"] = _csv(
            ["sensor", "hours", "lag_hours", "reference_mean", "mae_raw", "mae_humidity",
             "mae_linear", "mae_boosted", "linear_meets_epa"],
            [[sid, s_["hours"], s_["lag_hours"], s_["reference_mean_ugm3"],
              s_["mae"]["raw"], s_["mae"]["humidity"], s_["mae"]["linear"], s_["mae"]["boosted"],
              s_["pooled_epa"].get("linear", {}).get("meets", {}).get("all", False)]
             for sid, s_ in sorted(rd["sensors"].items())])
    ms = results.get("multi_seed")
    if ms:
        rows = []
        for key in sorted(ms["tuned"]["metrics"]):
            t_, u_ = ms["tuned"]["metrics"][key], ms["untuned"]["metrics"][key]
            rows.append([key, t_["mean"], t_["ci_low"], t_["ci_high"],
                         u_["mean"], u_["ci_low"], u_["ci_high"]])
        out["multi_seed.csv"] = _csv(
            ["metric", "tuned_mean", "tuned_ci_low", "tuned_ci_high",
             "untuned_mean", "untuned_ci_low", "untuned_ci_high"], rows)
        share_rows = []
        for src, row in sorted(ms["untuned"]["label_shares_vs_bands"]["by_source"].items()):
            share_rows.append([src, row["share"], row["published_low"],
                               row["published_high"], row["within"]])
        out["multi_seed_untuned_shares.csv"] = _csv(
            ["source", "mean_share", "published_low", "published_high", "within"],
            share_rows)
    fh = results.get("forecast_honesty")
    if fh:
        rows = []
        for h, row in sorted(fh["horizons"].items(), key=lambda kv: int(kv[0])):
            rows.append([h, row.get("skill_vs_persistence"),
                         row.get("skill_vs_diurnal"),
                         row.get("interval_coverage"),
                         row.get("interval_width"), row.get("n")])
        out["forecast_honesty.csv"] = _csv(
            ["horizon_h", "skill_vs_persistence", "skill_vs_diurnal",
             "interval_coverage", "interval_width", "n"], rows)
        out["forecast_honesty_bounds.csv"] = _csv(
            ["hypothesis", "within_bound"],
            [["H1_skill_vs_persistence_positive",
              fh["H1_skill_vs_persistence_positive"]["within_bound"]],
             ["H2_skill_vs_diurnal_positive",
              fh["H2_skill_vs_diurnal_positive"]["within_bound"]],
             ["H3_coverage_near_nominal",
              fh["H3_coverage_near_nominal"]["within_bound"]]])
    pc = results.get("pooled_colocation")
    if pc:
        out["pooled_colocation.csv"] = _csv(
            ["dataset", "unit", "sensor_family", "hours", "has_rh",
             "mae_raw", "mae_humidity"],
            [[u["dataset"], u["unit"], u["sensor_family"], u["hours"],
              u["has_rh"], u["mae_raw"], u.get("mae_humidity")]
             for u in pc["units"]])
        out["pooled_colocation_bounds.csv"] = _csv(
            ["hypothesis", "within_bound"],
            [["H1_humidity_helps_majority",
              pc["H1_humidity_helps_majority"]["within_bound"]],
             ["H2_sps_and_pms_each_helped",
              pc["H2_sps_and_pms_each_helped"]["within_bound"]],
             ["H3_ratio_nearer_mie",
              pc["H3_ratio_nearer_mie"]["within_bound"]]])
    return out


def write(results: Mapping[str, Any], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in sorted(build(results).items()):
        path = directory / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths
