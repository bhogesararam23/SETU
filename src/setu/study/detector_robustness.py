"""The fault detector after the reordered-delivery correction, and off its own parameters.

Registered as X016. Three questions, all about detection only (no cycle is run):

* with the lag signal taken from a low quantile, is a duplicated, reordered node
  still named a clock-skewed one (H1)?
* at the fault parameters X015 used, are all four detectable faults still named
  on the right victim with no false positive (H2)?
* on twelve parameter variants the detector's thresholds were not written
  against, how many are named, and is anything raised on a healthy node (H3)?

The generator, the detector and this study share an author, so a pass is a
regression result and says nothing about real nodes. Every count is
deterministic; no interval or p-value is reported.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd

from ..field import faults as fault_detect
from ..field import simulate
from ..field.store import Store
from .fleet_faults import ingest

VICTIMS = (0, 1, 2)
DETECTABLE = fault_detect.FAULT_NAMES
#: (fault, parameter overrides) not used when the detector's thresholds were written.
VARIANTS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("clock_skew", {"skew_minutes": -4.0}), ("clock_skew", {"skew_minutes": -12.0}),
    ("clock_skew", {"skew_minutes": 8.0}), ("clock_skew", {"skew_minutes": 15.0}),
    ("reboot_loop", {"reboot_every": 6}), ("reboot_loop", {"reboot_every": 24}),
    ("reboot_loop", {"reboot_every": 48}),
    ("outage_flood", {"outage_hours": 8.0}), ("outage_flood", {"outage_hours": 12.0}),
    ("outage_flood", {"outage_hours": 36.0}),
    ("stuck_vane", {"stuck_vane_deg": 90.0}), ("stuck_vane", {"stuck_vane_deg": 330.0}),
)


def _named(store: Store, now, victim: str, lag_quantile: float | None) -> tuple[list[str], list[str]]:
    kw = {} if lag_quantile is None else {"lag_quantile": lag_quantile}
    findings = fault_detect.detect(store, now=now, **kw)
    on_victim = sorted({f.fault for f in findings if f.node == victim})
    elsewhere = sorted(f"{f.node}:{f.fault}" for f in findings if f.node != victim)
    return on_victim, elsewhere


def run(hourly: pd.DataFrame, site, *, nodes: int = 8, hours: int = 72,
        seed: int = 20261010, lag_quantile: float | None = None) -> dict[str, object]:
    end = hourly.index[-1]
    now = (end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime()
           + timedelta(minutes=55))

    rejected: dict[str, int] = {}

    def build(faults, label: str = "", **kw) -> Store:
        store = Store(":memory:")
        counts = ingest(store, list(simulate.frames_for(
            hourly, site, node_count=nodes, hours=hours, end=end, seed=seed,
            faults=faults, **kw)), now, skip_rejected=True)
        if counts["rejected"]:
            rejected[label] = counts["rejected"]
        return store

    clean_on, clean_else = _named(build(None), now, "none", lag_quantile)
    clean_findings = clean_on + clean_else

    original: list[dict[str, Any]] = []
    for fault in (*DETECTABLE, "duplicate_reorder"):
        for v in VICTIMS:
            victim = f"{site.id}-{v:02d}"
            on, elsewhere = _named(build({v: fault}, f"{fault}@{victim}"), now, victim, lag_quantile)
            original.append({"fault": fault, "victim": victim, "named": on,
                             "elsewhere": elsewhere, "correct": fault in on})

    variants: list[dict[str, Any]] = []
    for fault, params in VARIANTS:
        victim = f"{site.id}-00"
        on, elsewhere = _named(build({0: fault}, f"{fault}{params}", **params), now, victim, lag_quantile)
        variants.append({"fault": fault, "params": params, "victim": victim, "named": on,
                         "elsewhere": elsewhere, "correct": fault in on})

    dup = [s for s in original if s["fault"] == "duplicate_reorder"]
    detect_orig = [s for s in original if s["fault"] in DETECTABLE]
    fp = ([("clean", f) for f in clean_findings]
          + [(s["fault"] + "@" + s["victim"], f) for s in original + variants for f in s["elsewhere"]])
    return {
        "fleet": {"nodes": nodes, "hours": hours, "seed": seed,
                  "lag_quantile": fault_detect.LAG_QUANTILE if lag_quantile is None else lag_quantile},
        "original_parameters": original, "variants": variants,
        "clean_findings": clean_findings,
        # Frames the ingest itself refused (a timestamp more than ten minutes ahead of
        # the server clock); the detector sees only what was stored.
        "frames_rejected_at_ingest": rejected,
        "hypotheses": {
            "H1_reordered_delivery_unnamed": {
                "placements": len(dup), "findings_on_victim": [s["named"] for s in dup],
                "holds": all(not s["named"] for s in dup)},
            "H2_original_faults_no_regression": {
                "recall": sum(s["correct"] for s in detect_orig) / max(1, len(detect_orig)),
                "hits": sum(s["correct"] for s in detect_orig), "placements": len(detect_orig),
                "false_positives": fp,
                "holds": all(s["correct"] for s in detect_orig) and not fp},
            "H3_untuned_variants": {
                "hits": sum(v["correct"] for v in variants), "variants": len(variants),
                "missed": [(v["fault"], v["params"]) for v in variants if not v["correct"]],
                "false_positives": fp,
                "holds": sum(v["correct"] for v in variants) >= 9 and not fp}},
        "note": "The generator, detector and study share an author; a pass is a regression "
                "result, not evidence for real nodes. Counts are deterministic.",
    }
