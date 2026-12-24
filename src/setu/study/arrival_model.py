"""Clock-skewed nodes under a realistic arrival model and a live server clock.

Registered as X017. Two things X015 and X016 hid are corrected here:

* a frame's simulated arrival time comes from its true emission time, not from the
  node's own (possibly wrong) timestamp, so a skewed clock shifts the arrival lag
  as it would on a real link;
* each frame is parsed against its own arrival time, as a running server would,
  so the ingest's ten-minute limit on timestamps ahead of the server clock applies
  frame by frame and a node running far enough ahead is refused.

X015 and X016 keep their original arrival model and reproduce byte-identically.
The generator, the detector and this study share an author, so detection counts
are regression results; every count is deterministic and no statistic is reported.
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
SKEWS = (-4.0, -12.0, 8.0, 15.0)
DETECTABLE = fault_detect.FAULT_NAMES
#: Registered threshold for H1: a skew is only expected to be named if this many of
#: its frames were stored.
MIN_STORED = 50


def run(hourly: pd.DataFrame, site, *, nodes: int = 8, hours: int = 72,
        seed: int = 20261010) -> dict[str, object]:
    end = hourly.index[-1]
    now = (end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime()
           + timedelta(minutes=55))

    def build(faults, **kw) -> tuple[Store, dict[str, int], list[dict]]:
        pairs = list(simulate.frames_with_true_time(
            hourly, site, node_count=nodes, hours=hours, end=end, seed=seed,
            faults=faults, **kw))
        docs = [d for d, _ in pairs]
        store = Store(":memory:")
        counts = ingest(store, docs, now, skip_rejected=True,
                        true_ts=[t for _, t in pairs], live_clock=True)
        return store, counts, docs

    def named(store: Store, victim: str, q: float | None = None) -> tuple[list[str], list[str]]:
        kw = {} if q is None else {"lag_quantile": q}
        findings = fault_detect.detect(store, now=now, **kw)
        return (sorted({f.fault for f in findings if f.node == victim}),
                sorted(f"{f.node}:{f.fault}" for f in findings if f.node != victim))

    def stored_for(store: Store, victim: str) -> int:
        return len(store.readings(victim, "2000-01-01T00:00:00Z"))

    clean_store, _, _ = build(None)
    clean_findings = [f"{f.node}:{f.fault}" for f in fault_detect.detect(clean_store, now=now)]

    skew_rows: list[dict[str, Any]] = []
    for minutes in SKEWS:
        victim = f"{site.id}-00"
        store, counts, docs = build({0: "clock_skew"}, skew_minutes=minutes)
        sent = sum(1 for d in docs if d["node"] == victim)
        stored = stored_for(store, victim)
        on, elsewhere = named(store, victim)
        skew_rows.append({"skew_minutes": minutes, "victim": victim, "sent": sent,
                          "stored": stored, "stored_fraction": stored / max(1, sent),
                          "rejected_at_ingest": counts["rejected"], "named": on,
                          "elsewhere": elsewhere})

    dup_rows: list[dict[str, Any]] = []
    for v in VICTIMS:
        victim = f"{site.id}-{v:02d}"
        store, _, _ = build({v: "duplicate_reorder"})
        q10, else10 = named(store, victim)
        q50, else50 = named(store, victim, 0.5)
        dup_rows.append({"victim": victim, "named_q10": q10, "named_q50": q50,
                         "elsewhere": sorted(set(else10) | set(else50))})

    orig_rows: list[dict[str, Any]] = []
    for fault in DETECTABLE:
        for v in VICTIMS:
            victim = f"{site.id}-{v:02d}"
            store, _, _ = build({v: fault})
            on, elsewhere = named(store, victim)
            orig_rows.append({"fault": fault, "victim": victim, "named": on,
                              "elsewhere": elsewhere, "correct": fault in on})

    eligible = [r for r in skew_rows if r["stored"] >= MIN_STORED]
    fp = (clean_findings + [f for r in skew_rows + dup_rows + orig_rows for f in r["elsewhere"]])
    f15 = next(r for r in skew_rows if r["skew_minutes"] == 15.0)
    f8 = next(r for r in skew_rows if r["skew_minutes"] == 8.0)
    return {
        "fleet": {"nodes": nodes, "hours": hours, "seed": seed,
                  "arrival": "true emission time + 30 s", "clock": "live (per-frame)"},
        "skew": skew_rows, "duplicate_reorder": dup_rows, "original_parameters": orig_rows,
        "clean_findings": clean_findings,
        "hypotheses": {
            "H1_lag_signal_names_stored_skews": {
                "eligible": [r["skew_minutes"] for r in eligible],
                "named": [r["skew_minutes"] for r in eligible if "clock_skew" in r["named"]],
                "holds": all("clock_skew" in r["named"] for r in eligible) and bool(eligible)},
            "H2_far_ahead_node_vanishes": {
                "stored_fraction_plus15": f15["stored_fraction"],
                "stored_fraction_plus8": f8["stored_fraction"],
                "holds": f15["stored_fraction"] < 0.10 and f8["stored_fraction"] >= 0.99},
            "H3_quantile_separates_reordering": {
                "named_by_q10": sum(1 for r in dup_rows if r["named_q10"]),
                "named_by_median_as_skew": sum(1 for r in dup_rows if "clock_skew" in r["named_q50"]),
                "holds": not any(r["named_q10"] for r in dup_rows)
                and sum(1 for r in dup_rows if "clock_skew" in r["named_q50"]) >= 2},
            "H4_no_regression_no_false_positive": {
                "recall": sum(r["correct"] for r in orig_rows) / max(1, len(orig_rows)),
                "hits": sum(r["correct"] for r in orig_rows), "placements": len(orig_rows),
                "false_positives": fp,
                "holds": all(r["correct"] for r in orig_rows) and not fp}},
        "note": "The arrival model is an assumption about a link; the generator, detector and "
                "study share an author. Counts are deterministic and carry no statistic.",
    }
