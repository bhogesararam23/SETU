"""Fleet faults read from what the nodes already sent.

The server never repairs a faulty node's data: dropping or editing a frame
would hide the very failure an operator needs to fix. Instead this module reads
the stored frames and names the faults that can be seen in them. `setu doctor`
and the console's Field tab show the result.

Four faults are recognised:

* `reboot_loop` - the node's `seq` starts again repeatedly (a restart every few
  frames), so its uptime is never more than one cycle.
* `outage_flood` - a long silence, then one arrival carrying a large burst of
  old timestamps (a store-and-forward buffer flushed after the link returned).
* `clock_skew` - the node's timestamps are offset from the rest of the fleet:
  either the arrival delay differs by minutes, or the timestamps step off the
  five-minute cadence grid the fleet reports on.
* `stuck_vane` - wind direction holds one value for hours while wind speed is
  above the measurable floor.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from .store import Store

#: Every fault kind this module can name.
FAULT_NAMES = ("reboot_loop", "outage_flood", "clock_skew", "stuck_vane")

#: A run this long with the same direction, at a speed above the floor, is a
#: stuck vane rather than calm air.
STUCK_VANE_HOURS = 6.0
STUCK_VANE_MIN_SPEED = 0.5
STUCK_VANE_TOLERANCE_DEG = 1.0
#: Reboot loop: at least this many sequence resets in the window.
MIN_REBOOTS = 2
#: A delayed burst: at least this many frames sharing one receive time and
#: spanning this many hours of readings, after an earlier normal arrival.
FLOOD_MIN_FRAMES = 20
FLOOD_MIN_SPAN_HOURS = 6.0
#: Clock skew: arrival delay or cadence phase differs from the fleet by this.
CLOCK_SKEW_SECONDS = 180.0
PHASE_SKEW_SECONDS = 60.0
#: The fleet's reporting cadence, used to check timestamp alignment.
CADENCE_SECONDS = 300.0
#: How far back stored frames are inspected.
WINDOW_DAYS = 7


@dataclasses.dataclass(frozen=True)
class FaultFinding:
    node: str
    fault: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"node": self.node, "fault": self.fault, "detail": self.detail}


def _parse_times(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True)


def _circular_diff(a: float, b: float, period: float) -> float:
    d = abs(a - b) % period
    return min(d, period - d)


#: Which quantile of a node's arrival lag (received minus timestamp) is compared
#: with the fleet's. The median was used first, and it reads reordered delivery
#: (a minority of frames arriving minutes late) as a clock offset. A real offset
#: shifts every frame's lag, the fastest included, so a low quantile separates
#: the two (X016).
LAG_QUANTILE = 0.1


def detect(store: Store, *, now: datetime | None = None,
           window_days: int = WINDOW_DAYS,
           lag_quantile: float = LAG_QUANTILE) -> list[FaultFinding]:
    """Find the faults visible in each node's stored frames."""
    now = now or datetime.now(UTC)
    # Anchor the window at the newest stored frame, not at the wall clock: a
    # replayed or offline deployment may hold a window from weeks ago, and the
    # same faults are in it. A live deployment's newest frame is today.
    seen = [pd.Timestamp(s["last_seen"]) for s in store.node_status(now)
            if s.get("last_seen")]
    anchor = max(seen).to_pydatetime() if seen else now
    since = anchor - timedelta(days=window_days)
    frames: dict[str, pd.DataFrame] = {}
    for node in store.nodes():
        df = store.readings(node, since)
        if not df.empty:
            frames[node] = df.sort_index()
    if not frames:
        return []

    # Both clock signals are measured against the fleet, so one skewed node
    # stands out while a whole fleet with the same small error does not.
    lags: dict[str, float] = {}
    phases: dict[str, float] = {}
    for node, df in frames.items():
        received = _parse_times(df["received_at"])
        lags[node] = float((received - df.index).dt.total_seconds().quantile(lag_quantile))
        secs = df.index.asi8 / 1e9
        phases[node] = float(pd.Series(secs % CADENCE_SECONDS).median())
    fleet_lag = float(pd.Series(lags).median()) if len(lags) >= 2 else None
    fleet_phase = float(pd.Series(phases).median()) if len(phases) >= 2 else None

    findings: list[FaultFinding] = []
    for node, df in frames.items():
        findings.extend(_node_faults(node, df, lags[node], phases[node],
                                     fleet_lag, fleet_phase))
    return findings


def _node_faults(node: str, df: pd.DataFrame, lag: float, phase: float,
                 fleet_lag: float | None, fleet_phase: float | None
                 ) -> list[FaultFinding]:
    out: list[FaultFinding] = []
    seq = df["seq"].astype(int)
    resets = int((seq.diff() < 0).sum())
    if resets >= MIN_REBOOTS:
        out.append(FaultFinding(
            node, "reboot_loop",
            f"sequence reset {resets} times; the node is restarting"))

    received = _parse_times(df["received_at"])
    for arrived, group in df.groupby(received, sort=True):
        if len(group) < FLOOD_MIN_FRAMES:
            continue
        span_h = (group.index.max() - group.index.min()).total_seconds() / 3600.0
        if span_h < FLOOD_MIN_SPAN_HOURS:
            continue
        earlier = bool((received < arrived - pd.Timedelta(hours=1)).any())
        if earlier:
            out.append(FaultFinding(
                node, "outage_flood",
                f"{len(group)} frames covering {span_h:.1f} h arrived at once at "
                f"{arrived:%Y-%m-%dT%H:%M:%SZ} after a silence"))
            break

    skew: str | None = None
    if fleet_lag is not None:
        offset = lag - fleet_lag
        if abs(offset) >= CLOCK_SKEW_SECONDS:
            direction = "ahead of" if offset < 0 else "behind"
            skew = (f"timestamps arrive {abs(offset) / 60:.1f} min {direction} the "
                    "rest of the fleet")
    if skew is None and fleet_phase is not None:
        offset = _circular_diff(phase, fleet_phase, CADENCE_SECONDS)
        if offset >= PHASE_SKEW_SECONDS:
            skew = f"timestamps sit {offset:.0f} s off the fleet's reporting grid"
    if skew is not None:
        out.append(FaultFinding(node, "clock_skew", skew))

    stoppage = _stuck_vane(df)
    if stoppage is not None:
        direction, hours = stoppage
        out.append(FaultFinding(
            node, "stuck_vane",
            f"wind direction held at {direction:.0f} deg for {hours:.1f} h "
            f"while wind was at least {STUCK_VANE_MIN_SPEED:g} m/s"))
    return out


def _stuck_vane(df: pd.DataFrame) -> tuple[float, float] | None:
    speed = df["wind_speed_ms"].astype(float)
    moving = df[speed >= STUCK_VANE_MIN_SPEED].dropna(subset=["wind_dir_deg"])
    if len(moving) < 2:
        return None
    dirs = moving["wind_dir_deg"].astype(float)
    start = moving.index[0]
    held = float(dirs.iloc[0])
    for ts, deg in zip(moving.index[1:], dirs.iloc[1:]):
        if _circular_diff(float(deg), held, 360.0) <= STUCK_VANE_TOLERANCE_DEG:
            hours = (ts - start).total_seconds() / 3600.0
            if hours >= STUCK_VANE_HOURS:
                return held, hours
        else:
            start = ts
            held = float(deg)
    return None


def by_node(findings: list[FaultFinding]) -> dict[str, list[dict[str, Any]]]:
    """Group findings the way the fleet endpoint shows them."""
    out: dict[str, list[dict[str, Any]]] = {}
    for f in findings:
        out.setdefault(f.node, []).append({"fault": f.fault, "detail": f.detail})
    return out
