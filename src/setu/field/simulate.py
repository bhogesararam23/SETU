"""A stand-in for a fleet, speaking the real wire format.

Hardware does not exist yet, so the service is exercised by a simulated fleet
that emits exactly the frames firmware would: `setu.node.v1`, five-minute
cadence, health bits, a sequence number that survives retries. It is built on
the digital twin, so every frame is marked as simulated in the *server's* view
only by where it was sent from - the wire format deliberately carries no such
flag, because a real node would not either, and the point is to test the path a
real node will take.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd

from .. import grid, twin
from ..config import Site
from ..errors import ConfigError

#: Twin number concentrations are per m^3; the PMS5003 reports per 0.1 L.
COUNT_SCALE = 1.0e4
BINS = ("0.3", "0.5", "1.0", "2.5", "5.0", "10.0")

#: Realistic faults a node can have. Each one changes frames the way the real
#: failure would on the wire, and nothing on the server is told about it.
FAULT_NAMES = ("reboot_loop", "outage_flood", "clock_skew", "stuck_vane")

#: Faults the generator can produce. `fault_plan` (used by `setu seed --faults`)
#: stays on the four the detector can name; duplicated and reordered frames are
#: an ingest-idempotency fault that leaves nothing to detect from stored frames,
#: because the store collapses duplicates, and so are not in the plan.
GENERATOR_FAULTS = (*FAULT_NAMES, "duplicate_reorder")
#: `duplicate_reorder`: share of frames sent twice, and the length of the
#: windows within which delivery order is shuffled.
DUPLICATE_SHARE = 0.2
REORDER_WINDOW = 12

#: Default clock offset for `clock_skew`: 8 minutes behind the server.
DEFAULT_SKEW_MINUTES = -8.0
#: Default direction for `stuck_vane`: one direction, never moving.
STUCK_VANE_DEG = 250.0


def fault_plan(node_count: int) -> dict[int, str]:
    """One fault per node for the first four nodes; the remaining nodes stay clean."""
    return {i: FAULT_NAMES[i] for i in range(min(node_count, len(FAULT_NAMES)))}


def cumulative(row: pd.Series, jitter: float = 1.0) -> dict[str, float]:
    """The twin's differential bins as the sensor reports them: cumulative.

    Twin bin `nX` holds particles between the previous cut and X, so the count
    above a cut is the sum of every bin from the next one up. Nothing above
    10 um exists in the twin; a PMS5003 sees a few, so `gt10.0` is a fixed
    small share of the 5-10 um bin rather than an impossible zero.
    """
    per = {b: float(row[f"n{b}"]) / COUNT_SCALE * jitter for b in BINS}
    above = {"gt0.3": per["0.5"] + per["1.0"] + per["2.5"] + per["5.0"] + per["10.0"],
             "gt0.5": per["1.0"] + per["2.5"] + per["5.0"] + per["10.0"],
             "gt1.0": per["2.5"] + per["5.0"] + per["10.0"],
             "gt2.5": per["5.0"] + per["10.0"],
             "gt5.0": per["10.0"],
             "gt10.0": 0.05 * per["10.0"]}
    return {k: round(v, 1) for k, v in above.items()}


def frames_for(*args, **kwargs) -> Iterator[dict]:
    """Node frames as the wire carries them: see `_frames` for the arguments.

    The stream carries no information about when each frame was truly emitted,
    because a real node's wire format does not.
    """
    for doc in _frames(*args, **kwargs):
        doc.pop(TRUE_TS_KEY, None)
        yield doc


def frames_with_true_time(*args, **kwargs) -> Iterator[tuple[dict, str]]:
    """The same frames paired with their true (unskewed) emission time.

    For simulating the server side: a clock-skewed node's own timestamp is wrong,
    but the server received the frame at the true time plus the link delay, so
    the arrival time of a frame must come from here, never from `doc["ts"]`.
    """
    for doc in _frames(*args, **kwargs):
        true_ts = doc.pop(TRUE_TS_KEY)
        yield doc, true_ts


#: Private key carrying a frame's true emission time through the fault transforms.
TRUE_TS_KEY = "_true_ts"


def _frames(hourly: pd.DataFrame, site: Site, node_count: int = 8,
               step_min: int = 5, seed: int = 20261010,
               end: pd.Timestamp | None = None, hours: int | None = None,
               faults: Mapping[int, str] | None = None,
               skew_minutes: float = DEFAULT_SKEW_MINUTES,
               outage_hours: float = 24.0, reboot_every: int = 12,
               stuck_vane_deg: float = STUCK_VANE_DEG) -> Iterator[dict]:
    """Yield node frames, oldest first, for `node_count` instrumented nodes.

    `hourly` is local-naive Open-Meteo background. Each hour of twin output is
    expanded to `60/step_min` frames with small independent jitter, which is
    what a real instrument's counting noise looks like at that cadence.

    `faults` maps a node index (0-based, in reporting order) to one of
    `GENERATOR_FAULTS`. A clean node is unchanged. A faulty node emits the same wire
    format, with the failure in the frames themselves:

    * `reboot_loop` - the node restarts every `reboot_every` frames: `seq` and
      `uptime_s` start again from the beginning, without any reset flag.
    * `outage_flood` - frames from the last outage window are held and sent at
      the end in one burst, with their original timestamps, after the node
      comes back.
    * `clock_skew` - every timestamp is shifted by `skew_minutes`.
    * `stuck_vane` - the wind vane reports one direction while wind continues.
    * `duplicate_reorder` - a node whose link retries: `DUPLICATE_SHARE` of the
      frames are sent twice, and delivery order is shuffled within windows of
      `REORDER_WINDOW` frames. Drawn from its own seeded stream, so adding the
      fault to one node never changes another node's frames.
    """
    unknown = set((faults or {}).values()) - set(GENERATOR_FAULTS)
    if unknown:
        raise ConfigError(f"unknown fault(s): {', '.join(sorted(unknown))}; "
                          f"choose from {', '.join(GENERATOR_FAULTS)}")
    faults = dict(faults or {})
    lattice = grid.instrumented(grid.build_lattice(site))
    t = twin.DigitalTwin(hourly, lattice, site, twin.TwinConfig())
    dead = set(t.health().query("dead").index) if "dead" in t.health() else set()
    picked = [n for n in lattice if n.id not in dead][:node_count]
    rng = np.random.default_rng(seed)
    per = 60 // step_min
    for idx, node in enumerate(picked):
        raw = t.raw(node)
        if end is not None:
            raw = raw[raw.index <= end]
        if hours is not None:
            raw = raw.iloc[-hours:]
        kind = faults.get(idx)
        seq = 0
        held: list[dict] = []
        for ts, row in raw.iterrows():
            base = ts.tz_localize(site.timezone).tz_convert("UTC")
            for k in range(per):
                seq += 1
                jit = 1.0 + 0.02 * rng.standard_normal()
                at = base + pd.Timedelta(minutes=k * step_min)
                doc = {
                    "schema": "setu.node.v1", "node": f"{site.id}-{idx:02d}",
                    "seq": seq, "ts": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    TRUE_TS_KEY: at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "uptime_s": seq * step_min * 60, "battery_mv": 3900,
                    "health": 0b01111,
                    "raw": {c: round(float(row[c]) * jit, 3)
                            for c in ("pm1", "pm25", "pm4", "pm10")},
                    "counts": cumulative(row, jit),
                    "met": {"rh": round(float(row["rh"]), 1),
                            "temp_c": round(float(row["temp_c"]), 1),
                            "pressure_hpa": round(float(row.get("pressure_hpa", 1005.0)), 1),
                            "wind_speed_ms": round(float(row["wind_speed_ms"]), 2),
                            "wind_dir_deg": round(float(row["wind_dir_deg"]), 0)},
                }
                if kind is None:
                    yield doc
                else:
                    held.append(doc)
        if kind == "reboot_loop":
            for i, doc in enumerate(held):
                boot = i % reboot_every + 1
                doc["seq"] = boot
                doc["uptime_s"] = boot * step_min * 60
        elif kind == "clock_skew":
            shift = pd.Timedelta(minutes=skew_minutes)
            for doc in held:
                at = pd.Timestamp(doc["ts"]) + shift
                doc["ts"] = at.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif kind == "stuck_vane":
            for doc in held:
                doc["met"]["wind_dir_deg"] = stuck_vane_deg
        elif kind == "outage_flood":
            held = _outage_then_flood(held, outage_hours)
        elif kind == "duplicate_reorder":
            held = _duplicate_and_reorder(held, np.random.default_rng((seed, idx, 7)))
        if held:
            yield from held


def _duplicate_and_reorder(docs: list[dict], rng: np.random.Generator) -> list[dict]:
    """Send a share of frames twice and shuffle delivery within short windows."""
    out: list[dict] = []
    for doc in docs:
        out.append(doc)
        if rng.random() < DUPLICATE_SHARE:
            out.append(copy.deepcopy(doc))
    for start in range(0, len(out), REORDER_WINDOW):
        window = out[start:start + REORDER_WINDOW]
        order = rng.permutation(len(window))
        out[start:start + REORDER_WINDOW] = [window[i] for i in order]
    return out


def _outage_then_flood(docs: list[dict], outage_hours: float,
                       tail_hours: float = 6.0) -> list[dict]:
    """Hold one outage window of frames, then send them at the end in a burst."""
    if not docs:
        return docs
    times = pd.DatetimeIndex([pd.Timestamp(d["ts"]) for d in docs])
    span_h = (times[-1] - times[0]).total_seconds() / 3600.0
    if span_h <= 2.0:
        return docs
    tail = min(tail_hours, span_h * 0.15)
    outage = min(outage_hours, max(0.0, span_h - tail - 1.0))
    if outage <= 0:
        return docs
    end_cut = times[-1] - pd.Timedelta(hours=tail)
    start_cut = end_cut - pd.Timedelta(hours=outage)
    normal = [d for d, t in zip(docs, times) if not (start_cut <= t < end_cut)]
    buffered = [d for d, t in zip(docs, times) if start_cut <= t < end_cut]
    return normal + buffered
