"""Dispatch reconciliation when late data arrive, scored against a clean run.

Registered as X018. The X015 outage scenario (a node silent for 24 hours, then one
burst of old frames) is run twice through the real cycle: once before the burst
arrives and once after. With reconciliation, the second cycle should leave every
healthy node's live (non-superseded) dispatches equal to the clean run's, keep the
first cycle's wrong ones as superseded rows with an audit trail, flag late
dispatches and not notify for them, and leave every scenario without an earlier
cycle alone. A dispatch a human approved must survive untouched.

The generator, the cycle and this study share an author, and only the outage path
involves two cycles, so flapping when background data or the model change between
cycles is not tested. Counts are deterministic; no statistic is reported.
"""

from __future__ import annotations

import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ..field import simulate
from ..field.cycle import FieldConfig, FieldRunner
from ..field.store import Store
from . import fleet_faults as ff

VICTIMS = (0, 1, 2)
LATE_HOURS = 6.0
FAR = timedelta(days=3650)


def _live(store: Store) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for d in store.dispatches(limit=1000):
        if d["status"] != "superseded":
            out.setdefault(d["node"], set()).add(d["id"])
    return out


def _cycle(store: Store, state: Path, now) -> FieldRunner:
    runner = FieldRunner(store, FieldConfig(state_dir=state, background_days=92, threshold=15.0,
                                            notify=True, late_after_hours=LATE_HOURS))
    runner.run_cycle(now)
    return runner


def run(hourly: pd.DataFrame, site, *, nodes: int = 8, hours: int = 72,
        victims=VICTIMS, seed: int = 20261010,
        committed: dict[str, Any] | None = None) -> dict[str, object]:
    end = hourly.index[-1]
    now = (end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime()
           + timedelta(minutes=55))

    def docs_for(faults):
        return list(simulate.frames_for(hourly, site, node_count=nodes, hours=hours, end=end,
                                        seed=seed, faults=faults))

    node_name = lambda i: f"{site.id}-{i:02d}"                              # noqa: E731
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        clean_store = Store(":memory:")
        ff.ingest(clean_store, docs_for(None), now)
        _cycle(clean_store, state, now)
        clean = _live(clean_store)
        clean_all = {d["id"] for d in clean_store.dispatches(limit=1000)}

        outage: list[dict[str, Any]] = []
        late_checks: list[dict[str, Any]] = []
        h5: dict[str, Any] = {}
        for v in victims:
            victim = node_name(v)
            docs = docs_for({v: "outage_flood"})
            own = [d for d in docs if d["node"] == victim]
            times = [pd.Timestamp(d["ts"]) for d in own]
            back = next((i for i in range(1, len(times)) if times[i] < times[i - 1]), None)
            burst_ids = {(d["node"], d["seq"], d["ts"]) for d in own[back:]}
            pre = [d for d in docs if (d["node"], d["seq"], d["ts"]) not in burst_ids]
            store = Store(":memory:")
            ff.ingest(store, pre, now)
            _cycle(store, state, now)
            t1_ids = {d["id"] for d in store.dispatches(limit=1000)}

            ff.ingest(store, docs, now)
            runner = _cycle(store, state, now)
            live = _live(store)
            all_rows = store.dispatches(limit=1000)
            superseded = [d for d in all_rows if d["status"] == "superseded"]
            audit = [e for e in store.audit_log(limit=1000) if e["event"] == "dispatch_superseded"]
            expected = {i for i in t1_ids if i not in clean_all}
            disturbed = sorted(n for n in set(live) | set(clean)
                               if n != victim and live.get(n, set()) != clean.get(n, set()))
            outage.append({
                "victim": victim, "disturbed_nodes": disturbed,
                "t1_dispatches": len(t1_ids), "t1_not_in_clean": sorted(expected),
                "superseded": sorted(d["id"] for d in superseded),
                # Issued from incomplete data, absent from the clean run, and never
                # replaced: the corrected data produce no dispatch for them at all.
                "unreplaced": sorted(expected - {d["id"] for d in superseded}),
                "superseded_have_link": all(d["evidence"].get("superseded_by") for d in superseded),
                "audit_events": len(audit),
                "t1_ids_missing_afterwards": sorted(t1_ids - {d["id"] for d in all_rows}),
                "summary_superseded": runner._superseded})
            # H3: every dispatch's lateness against the predicate, and its notifications
            queued = {r["dispatch_id"] for r in store.due_outbox(now + FAR, limit=10000)}
            for d in all_rows:
                age = (pd.Timestamp(now) - pd.Timestamp(d["dispatched_at"])).total_seconds() / 3600
                flagged = "late" in d["evidence"].get("evidence", {})
                late_checks.append({"id": d["id"], "age_hours": round(age, 2),
                                    "late_by_rule": age > LATE_HOURS, "flagged": flagged,
                                    "notification_queued": d["id"] in queued})

        # H5, on its own store so the approval cannot colour the placements above:
        # approve a healthy node's first-cycle dispatch that the corrected data contradict.
        victim0 = node_name(victims[0])
        docs0 = docs_for({victims[0]: "outage_flood"})
        own0 = [d for d in docs0 if d["node"] == victim0]
        times0 = [pd.Timestamp(d["ts"]) for d in own0]
        back0 = next((i for i in range(1, len(times0)) if times0[i] < times0[i - 1]), None)
        burst0 = {(d["node"], d["seq"], d["ts"]) for d in own0[back0:]}
        store5 = Store(":memory:")
        ff.ingest(store5, [d for d in docs0 if (d["node"], d["seq"], d["ts"]) not in burst0], now)
        _cycle(store5, state, now)
        for d in store5.dispatches(limit=1000):
            if d["node"] != victim0 and d["id"] not in clean_all and d["status"] == "pending":
                h5 = {"approved": d["id"], "node": d["node"], "lever": d["lever"]}
                store5.sign_off(d["id"], "officer", "approved", "crew sent")
                break
        ff.ingest(store5, docs0, now)
        _cycle(store5, state, now)
        if h5:
            row = store5.dispatch(h5["approved"])
            same = [d for d in store5.dispatches(limit=1000)
                    if d["node"] == h5["node"] and d["lever"] == h5["lever"] and d["id"] != h5["approved"]
                    and abs(pd.Timestamp(d["dispatched_at"]) - pd.Timestamp(row["dispatched_at"]))
                    < pd.Timedelta(minutes=90)]
            h5.update(status_after=row["status"], second_dispatches_in_dwell=[d["id"] for d in same])

        # H4: scenarios with no earlier cycle, recomputed with the new cycle code.
        single: list[dict[str, Any]] = []
        for fault in ("reboot_loop", "clock_skew", "stuck_vane", "duplicate_reorder"):
            for v in victims:
                victim = node_name(v)
                store = Store(":memory:")
                ff.ingest(store, docs_for({v: fault}), now)
                _cycle(store, state, now)
                live = _live(store)
                cl, vi = clean.get(victim, set()), live.get(victim, set())
                disturbed = sorted(n for n in set(live) | set(clean)
                                   if n != victim and live.get(n, set()) != clean.get(n, set()))
                single.append({"fault": fault, "victim": victim, "victim_dispatches": len(vi),
                               "added": sorted(vi - cl), "removed": sorted(cl - vi),
                               "disturbed_nodes": disturbed})

    differences: list[Any] = []
    if committed:
        base = {(s["fault"], s["victim"]): s for s in committed["scenarios"]}
        for s in single:
            c = base.get((s["fault"], s["victim"]))
            if c is None or any(c[k] != s[k] for k in ("victim_dispatches", "added", "removed",
                                                       "disturbed_nodes")):
                differences.append((s["fault"], s["victim"]))
        if committed["fleet"]["clean_dispatches"] != len(clean_all):
            differences.append(("clean", "-"))
    late_wrong = [c["id"] for c in late_checks if c["late_by_rule"] != c["flagged"]
                  or (c["late_by_rule"] and c["notification_queued"])]
    return {
        "fleet": {"nodes": nodes, "hours": hours, "seed": seed, "victims": list(victims),
                  "clean_dispatches": len(clean_all), "late_after_hours": LATE_HOURS},
        "outage": outage, "single_cycle": single, "late_checks": late_checks, "approved_case": h5,
        "hypotheses": {
            "H1_healthy_nodes_match_clean": {
                "disturbed": [(o["victim"], o["disturbed_nodes"]) for o in outage if o["disturbed_nodes"]],
                "holds": not any(o["disturbed_nodes"] for o in outage)},
            "H2_supersede_not_delete": {
                "per_placement": [{"victim": o["victim"], "superseded": len(o["superseded"]),
                                   "expected": len(o["t1_not_in_clean"]), "audit": o["audit_events"],
                                   "linked": o["superseded_have_link"],
                                   "missing": o["t1_ids_missing_afterwards"]} for o in outage],
                "holds": all(len(o["superseded"]) == len(o["t1_not_in_clean"])
                             and o["audit_events"] == len(o["superseded"]) and o["superseded_have_link"]
                             and not o["t1_ids_missing_afterwards"] for o in outage)},
            "H3_late_flag_and_no_notice": {
                "dispatches_checked": len(late_checks),
                "late": sum(1 for c in late_checks if c["late_by_rule"]),
                "wrong": late_wrong, "holds": not late_wrong},
            "H4_single_cycle_unchanged": {"differences": differences, "scenarios": len(single),
                                          "holds": not differences and committed is not None},
            "H5_approved_survives": {
                "case": h5, "holds": bool(h5) and h5.get("status_after") == "approved"
                and not h5.get("second_dispatches_in_dwell")}},
        "note": "Only the outage path involves two cycles; flapping when background data or the "
                "model change between cycles is not tested. Counts are deterministic; the "
                "generator, cycle and study share an author.",
    }
