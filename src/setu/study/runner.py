"""Run the studies and write `results/study/*.json` and `results/STUDY.md`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Sequence

from .. import grid, pipeline, twin
from ..config import load_action_table, load_site
from ..io import openmeteo as om
from ..io.cache import HttpCache
from ..report import RESULTS_DIR
from . import (attribution_ablation, calibration_cv, robustness, sensitivity)

STUDIES = ("calibration", "attribution", "sensitivity", "robustness")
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
        add("EPA targets (Duvall et al. 2021): R^2 >= 0.70, slope 1.0 +/- 0.35, "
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
    return "\n".join(L) + "\n"
