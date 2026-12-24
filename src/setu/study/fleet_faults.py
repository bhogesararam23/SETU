"""What fleet faults do to the live cycle, scored against an identical clean run.

Registered as X015. One simulated fleet of eight nodes is put through the real
ingest, store and cycle path several times: clean, and with a single fault on a
single victim node (three victim placements per fault, which are replicates of
the scenario and not a sample). Faults are injected into the frames, as the
failure would appear on the wire; nothing on the server is told about them.

Measured, per scenario:

* the victim's dispatch ids and every other node's, against the clean run;
* for an outage, the cycle before and after the late burst arrives;
* frames stored against distinct frames sent;
* what `faults.detect` names.

Every count is deterministic given the fleet, the seed and the victim, so no
interval or p-value is produced and none should be inferred. The detector's
thresholds were written beside the fault generator, so scoring it on the
generator's own faults is an optimistic test.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ..field import faults as fault_detect
from ..field import simulate
from ..field.cycle import FieldConfig, FieldRunner
from ..field.schema import FrameRejected, parse_frame
from ..field.store import Store

VICTIMS = (0, 1, 2)
FAULTS = simulate.GENERATOR_FAULTS
DETECTABLE = fault_detect.FAULT_NAMES
#: X015 was registered and run with the median arrival lag; it keeps that
#: behaviour (X016 registers and measures the corrected 10th-percentile signal)
#: so its committed results still reproduce.
MEDIAN_LAG = 0.5
#: A dispatch is "backfilled" when its trigger is this much older than the cycle.
LATE_HOURS = 6.0
LATE_WORDS = ("late", "stale", "backfill")


def ingest(store: Store, docs: Sequence[dict], now, *, skip_rejected: bool = False,
           true_ts: Sequence[str] | None = None, live_clock: bool = False
           ) -> dict[str, int]:
    """Put frames through parse_frame and the store, with realistic arrival times.

    A frame arrives 30 s after it was taken; a frame older than one already seen
    from the same node (a held buffer being flushed) arrives at the flush time.

    By default "taken" is the frame's own timestamp, which is what X015 and X016
    used. That makes a clock-skewed node's arrival lag blind to its skew. With
    `true_ts` (one true emission time per frame, in order) arrival comes from true
    time instead, as it would on a real link (X017). With `live_clock` each frame
    is parsed against its own arrival time, as a running server would, so the
    ingest's limit on timestamps ahead of the server clock applies per frame;
    otherwise every frame is parsed against `now`.
    """
    arrivals: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    accepted = rejected = 0
    for i, doc in enumerate(docs):
        ts = pd.Timestamp(true_ts[i] if true_ts is not None else doc["ts"])
        max_ts, flush_at = arrivals.get(doc["node"], (None, None))
        if max_ts is not None and ts < max_ts:
            received = flush_at
        else:
            received = ts + pd.Timedelta(seconds=30)
            if max_ts is None or ts > max_ts:
                max_ts, flush_at = ts, received
            arrivals[doc["node"]] = (max_ts, flush_at)
        try:
            frame = parse_frame(doc, received.to_pydatetime() if live_clock else now)
        except FrameRejected:
            if not skip_rejected:
                raise
            rejected += 1          # ingest refused it (for example a timestamp too far ahead)
            continue
        accepted += int(store.add_frame(frame, received_at=received))
    distinct = len({(d["node"], d["seq"], d["ts"]) for d in docs})
    out = {"sent": len(docs), "distinct_sent": distinct, "accepted": accepted,
           "stored": sum(len(store.readings(n, "2000-01-01T00:00:00Z")) for n in store.nodes())}
    if skip_rejected:
        out["rejected"] = rejected
    return out


def _has_late_marker(obj: Any) -> bool:
    if isinstance(obj, dict):
        return any(any(w in str(k).lower() for w in LATE_WORDS) or _has_late_marker(v)
                   for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_late_marker(v) for v in obj)
    return False


def _dispatch_map(store: Store) -> dict[str, dict[str, Any]]:
    return {d["id"]: d for d in store.dispatches(limit=500)}


def _by_node(dispatches: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for did, d in dispatches.items():
        out.setdefault(d["node"], set()).add(did)
    return out


def _cycle(store: Store, runner_dir: Path, now) -> dict[str, dict[str, Any]]:
    cfg = FieldConfig(state_dir=runner_dir, background_days=92, threshold=15.0)
    FieldRunner(store, cfg).run_cycle(now)
    return _dispatch_map(store)


def run(hourly: pd.DataFrame, site, *, nodes: int = 8, hours: int = 72,
        victims: Sequence[int] = VICTIMS, seed: int = 20261010) -> dict[str, object]:
    end = hourly.index[-1]
    now = (end.tz_localize(site.timezone).tz_convert("UTC").to_pydatetime()
           + timedelta(minutes=55))
    node_name = lambda i: f"{site.id}-{i:02d}"                       # noqa: E731

    def docs_for(faults):
        return list(simulate.frames_for(hourly, site, node_count=nodes, hours=hours,
                                        end=end, seed=seed, faults=faults))

    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        clean_store = Store(":memory:")
        clean_docs = docs_for(None)
        clean_ingest = ingest(clean_store, clean_docs, now)
        clean = _cycle(clean_store, state, now)
        clean_by_node = _by_node(clean)
        clean_findings = fault_detect.detect(clean_store, now=now, lag_quantile=MEDIAN_LAG)

        scenarios: list[dict[str, Any]] = []
        for fault in FAULTS:
            for v in victims:
                victim = node_name(v)
                docs = docs_for({v: fault})
                store = Store(":memory:")
                outage_before: dict[str, dict[str, Any]] | None = None
                burst_from = None
                if fault == "outage_flood":
                    # The burst starts where one node's timestamps first step back.
                    own = [d for d in docs if d["node"] == victim]
                    times = [pd.Timestamp(d["ts"]) for d in own]
                    back = next((i for i in range(1, len(times)) if times[i] < times[i - 1]), None)
                    if back is not None:
                        burst = own[back:]
                        burst_ids = {(d["node"], d["seq"], d["ts"]) for d in burst}
                        pre = [d for d in docs if (d["node"], d["seq"], d["ts"]) not in burst_ids]
                        ingest(store, pre, now)
                        outage_before = _cycle(store, state, now)
                        burst_from = (min(times[back:]), max(times[back:]))
                        counts = ingest(store, docs, now)
                    else:
                        counts = ingest(store, docs, now)
                else:
                    counts = ingest(store, docs, now)
                after = _cycle(store, state, now)
                by_node = _by_node(after)
                victim_ids = by_node.get(victim, set())
                clean_ids = clean_by_node.get(victim, set())
                d_val = len(victim_ids ^ clean_ids) / max(1, len(clean_ids))
                disturbed = sorted(n for n in set(by_node) | set(clean_by_node)
                                   if n != victim and by_node.get(n, set()) != clean_by_node.get(n, set()))
                findings = [f.as_dict() for f in fault_detect.detect(store, now=now, lag_quantile=MEDIAN_LAG)]
                rec: dict[str, Any] = {
                    "fault": fault, "victim": victim, "victim_index": v,
                    "victim_dispatches": len(victim_ids), "clean_dispatches": len(clean_ids),
                    "added": sorted(victim_ids - clean_ids), "removed": sorted(clean_ids - victim_ids),
                    "D": round(d_val, 4), "disturbed_nodes": disturbed,
                    "ingest": counts, "findings": findings}
                if outage_before is not None and burst_from is not None:
                    before_ids = {d for d, x in outage_before.items() if x["node"] == victim}
                    cut = pd.Timestamp(now) - pd.Timedelta(hours=LATE_HOURS)
                    backfilled = [d for d in victim_ids - before_ids
                                  if pd.Timestamp(after[d]["dispatched_at"]) < cut]
                    in_window = [d for d in clean_ids
                                 if burst_from[0] <= pd.Timestamp(clean[d]["dispatched_at"]) <= burst_from[1]]
                    rec["outage"] = {
                        "window": [str(burst_from[0]), str(burst_from[1])],
                        "dispatches_before_burst": len(before_ids),
                        "clean_dispatches_in_window": len(in_window),
                        "backfilled": sorted(backfilled),
                        "marked_late": any(_has_late_marker(after[d]) for d in backfilled)}
                scenarios.append(rec)

    def sc(fault):
        return [s for s in scenarios if s["fault"] == fault]

    h1_viol = [(s["fault"], s["victim"], s["disturbed_nodes"]) for s in scenarios if s["disturbed_nodes"]]
    keep = ("clock_skew", "duplicate_reorder", "reboot_loop")
    h2_viol = [(s["fault"], s["victim"], s["D"]) for f in keep for s in sc(f) if s["D"] > 0.10]
    h3_viol = [(s["victim"], s["added"], s["removed"]) for s in sc("stuck_vane") if s["added"] or s["removed"]]
    applicable = [s for s in sc("outage_flood") if s.get("outage", {}).get("clean_dispatches_in_window", 0) >= 1]
    h4_hits = [s for s in applicable if s["outage"]["backfilled"] and not s["outage"]["marked_late"]]
    h5_viol = [(s["fault"], s["victim"], s["ingest"]) for s in scenarios
               if s["ingest"]["stored"] != s["ingest"]["distinct_sent"]]
    false_pos: list[tuple[str, str, str]] = []
    for s in scenarios:
        for f in s["findings"]:
            if f["node"] != s["victim"]:
                false_pos.append((s["fault"], s["victim"], f"{f['node']}:{f['fault']}"))
    false_pos += [("clean", "-", f"{f.node}:{f.fault}") for f in clean_findings]
    detectable_scen = [s for s in scenarios if s["fault"] in DETECTABLE]
    hits = sum(1 for s in detectable_scen
               if any(f["node"] == s["victim"] and f["fault"] == s["fault"] for f in s["findings"]))
    return {
        "fleet": {"nodes": nodes, "hours": hours, "seed": seed, "victims": list(victims),
                  "clean_dispatches": len(clean), "clean_ingest": clean_ingest},
        "scenarios": scenarios,
        "hypotheses": {
            "H1_isolation": {"holds": not h1_viol, "violations": h1_viol},
            "H2_intact_readings_within_10pct": {"holds": not h2_viol, "violations": h2_viol,
                                                "max_D": max((s["D"] for f in keep for s in sc(f)), default=0.0)},
            "H3_stuck_vane_changes_nothing": {"holds": not h3_viol, "violations": h3_viol},
            "H4_late_burst_backfills_unmarked": {
                "applicable_placements": len(applicable), "holds": bool(h4_hits),
                "backfilled_counts": [len(s["outage"]["backfilled"]) for s in applicable],
                "marked_late": [s["outage"]["marked_late"] for s in applicable]},
            "H5_no_frame_lost": {"holds": not h5_viol, "violations": h5_viol},
            "H6_detector": {"recall": hits / max(1, len(detectable_scen)),
                            "placements": len(detectable_scen), "hits": hits,
                            "false_positives": false_pos, "holds": hits == len(detectable_scen) and not false_pos}},
        "note": "Faults are encodings of failure modes, not observations; the detector was "
                "written beside the generator, so H6 is a regression guard. Counts are "
                "deterministic: no inferential statistic is reported.",
    }
