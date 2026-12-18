"""Static figures from the committed study results.

Deterministic on purpose: SVG with a fixed hash salt, no embedded date and text
kept as text, so regenerating from unchanged JSON gives identical bytes and a
changed figure means a changed number. Two colours only, used for meaning and
never for decoration: blue for an estimate, vermillion for a result that failed
its bound or an outcome that falsified a hypothesis. Both pass the palette
validator for separation under colour-vision deficiency, and every point is also
labelled by position and text, so colour is never the only channel.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, VERMILLION, INK, GRID = "#0072B2", "#D55E00", "#1f2937", "#d1d5db"

matplotlib.rcParams.update({
    "svg.hashsalt": "setu", "svg.fonttype": "none", "font.size": 9,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "figure.dpi": 100,
})


def _save(fig, directory: Path, name: str) -> Path:
    path = directory / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight",
                metadata={"Date": None, "Creator": "setu"})
    plt.close(fig)
    return path


def _forest(results: Mapping[str, Any], directory: Path) -> Path | None:
    """One panel per measure: MAE (ug/m3) and accuracy are different scales and
    never share an axis."""
    panels = []
    for study, xlabel, favourable in (
            ("calibration", "boosted minus alternative, MAE (ug/m3)", lambda e: e < 0),
            ("attribution", "full minus variant, accuracy", lambda e: e > 0)):
        block = results.get(study)
        if not block:
            continue
        rows = []
        for name, c in block["contrasts"].items():
            est = c.get("mean", c.get("accuracy_gain"))
            rows.append((name.split("_minus_", 1)[1].replace("_", " "), est,
                         c["ci_low"], c["ci_high"], not favourable(est)))
        panels.append((xlabel, sorted(rows, key=lambda r: r[1]), study))
    if not panels:
        return None
    height = 0.3 * sum(len(p[1]) for p in panels) + 0.9 * len(panels) + 0.6
    fig, axs = plt.subplots(len(panels), 1, figsize=(6.6, height), squeeze=False,
                            gridspec_kw={"height_ratios": [len(p[1]) + 1.5 for p in panels]})
    for ax, (xlabel, rows, study) in zip(axs[:, 0], panels):
        for i, (label, est, lo, hi, bad) in enumerate(rows):
            col = VERMILLION if bad else BLUE
            ax.plot([lo, hi], [i, i], color=col, lw=1.6, solid_capstyle="round")
            ax.plot(est, i, "o", color=col, ms=5, mec="white", mew=1)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel(xlabel + "; 95% bootstrap interval over nodes")
        ax.set_title(study, loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Contrasts (blue favours the model, vermillion opposes it)", x=0.01,
                 ha="left", fontsize=9)
    fig.tight_layout()
    return _save(fig, directory, "contrasts")


def _sensitivity(results: Mapping[str, Any], directory: Path) -> Path | None:
    s = results.get("sensitivity")
    if not s:
        return None
    axes_spec = [("action_level_ugm3", "Action level (ug/m3)"),
                 ("min_source_posterior", "Posterior floor"),
                 ("min_dwell_minutes", "Dwell (min)")]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5), sharey=False)
    for ax, (key, label) in zip(axs, axes_spec):
        rows = s["axes"][key]
        xs = [float(r["value"]) for r in rows]
        ys = [r["dispatches_per_node_day"] for r in rows]
        ax.plot(xs, ys, color=BLUE, lw=1.6)
        for r, x, y in zip(rows, xs, ys):
            shipped = r["shipped"]
            ax.plot(x, y, "o", ms=6 if shipped else 4, color=BLUE,
                    mfc=BLUE if shipped else "white", mec=BLUE)
        ax.set_xlabel(label)
        ax.set_ylim(0, max(ys) * 1.12)
    axs[0].set_ylabel("dispatches per node-day")
    fig.suptitle("Response sensitivity: filled point is the shipped value", x=0.01,
                 ha="left", fontsize=9)
    fig.tight_layout()
    return _save(fig, directory, "sensitivity")


def _robustness(results: Mapping[str, Any], directory: Path) -> Path | None:
    r = results.get("robustness")
    if not r:
        return None
    names = ["forecast_skill_1h", "forecast_skill_3h", "forecast_skill_6h"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, n in enumerate(names):
        vals = [h[n] for h in r["per_seed"].values() if n in h]
        bad = any(v <= 0 for v in vals)
        ax.plot([i] * len(vals), vals, "o", color=VERMILLION if bad else BLUE,
                ms=5, mec="white", mew=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["1 h", "3 h", "6 h"])
    ax.set_ylabel("skill vs persistence")
    ax.set_title("One point per twin seed; vermillion if any seed is <= 0", loc="left",
                 fontsize=8.5)
    ax.grid(axis="x", visible=False)
    return _save(fig, directory, "forecast_skill_by_seed")


def _misspec(results: Mapping[str, Any], directory: Path) -> Path | None:
    m = results.get("misspecification")
    if not m:
        return None
    def label(row: Mapping[str, Any]) -> str:
        v = row["value"]
        return f"{row['parameter']} = " + ("default" if v is None else f"{v:g}")

    labels = [label(s) for s in m["settings"]]
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(labels) + 1.2))
    for i, s in enumerate(reversed(m["settings"])):
        for key, marker, col in (("mae_humidity", "s", INK), ("mae_boosted", "o", BLUE)):
            v = s["metrics"][key]
            ax.plot([v["ci_low"], v["ci_high"]], [i, i], color=col, lw=1, alpha=0.7)
            ax.plot(v["mean"], i, marker, color=col, ms=4.5, mec="white", mew=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(list(reversed(labels)))
    ax.set_xlabel("MAE (ug/m3), mean and interval over seeds")
    ax.set_title("Twin perturbed, pipeline unchanged: square = humidity only, circle = boosted",
                 loc="left", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    return _save(fig, directory, "misspecification")


def _realdata(results: Mapping[str, Any], directory: Path) -> Path | None:
    r = results.get("realdata")
    if not r:
        return None
    sensors = sorted(r["sensors"])
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    width = 0.2
    for j, (method, col, mk) in enumerate((("raw", VERMILLION, "s"), ("humidity", INK, "^"),
                                           ("linear", BLUE, "o"), ("boosted", "#7a8ca3", "D"))):
        ys = [r["sensors"][s]["mae"][method] for s in sensors]
        ax.plot([i + (j - 1.5) * width for i in range(len(sensors))], ys, mk, color=col, ms=5,
                mec="white", mew=0.8, label=method)
    ax.set_xticks(range(len(sensors)))
    ax.set_xticklabels(sensors)
    ax.set_xlabel("SPS30 unit")
    ax.set_ylabel("MAE vs reference (ug/m3)")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="x", visible=False)
    return _save(fig, directory, "real_sps30_mae")


def build(results: Mapping[str, Any], directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    made = [f(results, directory) for f in (_forest, _sensitivity, _robustness, _misspec, _realdata)]
    return [p for p in made if p is not None]
