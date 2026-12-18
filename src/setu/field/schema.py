"""The frame a node sends, and the checks that decide whether to keep it.

`setu.node.v1` is the contract between firmware and server. It is validated at
the edge for two different reasons, and the two are kept apart:

* A frame that is *malformed* (unknown schema, a negative mass, an invented
  timestamp) is rejected with a reason. The node's retry buffer should not be
  poisoned by data nobody can use.
* A frame that is well formed but *suspect* (a dead optical bench reporting
  zeros, PM2.5 above PM10, humidity out of range, tamper switch open) is kept,
  with flags. Dropping it would hide the very failure the quarantine logic
  needs to see.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from ..errors import SetuError

SCHEMA = "setu.node.v1"

#: The six PMS5003 cumulative number counts, per 0.1 L, exactly as the sensor
#: reports them: `gt0.5` is every particle larger than 0.5 um, so each count
#: contains the ones after it. The firmware sends them unaltered; turning them
#: into the differential bins the models use is the server's job
#: (`aggregate.to_model_bins`), where it can be tested and changed in one place.
COUNT_BINS = ("gt0.3", "gt0.5", "gt1.0", "gt2.5", "gt5.0", "gt10.0")
MASS = ("pm1", "pm25", "pm4", "pm10")

#: Bits of the firmware health byte.
HEALTH_BITS = {
    "sps_ok": 1 << 0, "pms_ok": 1 << 1, "bme_ok": 1 << 2,
    "wind_ok": 1 << 3, "tamper": 1 << 4, "low_power": 1 << 5,
}

#: Frames older or newer than this against the server clock are refused. A node
#: whose RTC never synced reports 1970; a frame from 2031 poisons every window.
MAX_PAST = timedelta(days=7)
MAX_FUTURE = timedelta(minutes=10)

#: Physical ceilings. The SPS30 saturates at 1000 ug/m3; anything above is a
#: fault, not an episode.
MASS_CEILING = 1500.0


class FrameRejected(SetuError):
    """A frame that cannot be stored; carries a machine-readable reason."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class Frame:
    node: str
    seq: int
    ts: datetime
    raw: Mapping[str, float | None]
    counts: Mapping[str, float | None]
    met: Mapping[str, float | None]
    health: int
    battery_mv: int | None
    uptime_s: int | None
    flags: tuple[str, ...]

    def as_row(self) -> dict[str, Any]:
        return {
            "node": self.node, "seq": self.seq,
            "ts": self.ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            **{k: self.raw.get(k) for k in MASS},
            **{k: self.counts.get(k) for k in COUNT_BINS},
            "rh": self.met.get("rh"), "temp_c": self.met.get("temp_c"),
            "pressure_hpa": self.met.get("pressure_hpa"),
            "wind_speed_ms": self.met.get("wind_speed_ms"),
            "wind_dir_deg": self.met.get("wind_dir_deg"),
            "health": self.health, "battery_mv": self.battery_mv,
            "flags": ",".join(self.flags),
        }


def _num(value: Any, name: str, lo: float, hi: float) -> float | None:
    """A finite number in range, or None for 'not measured'. Never a guess."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrameRejected("bad_type", f"{name} must be a number or null")
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value) or value < lo or value > hi:
        raise FrameRejected("out_of_range",
                            f"{name}={value} is outside [{lo}, {hi}]")
    return value


def _parse_ts(value: Any, now: datetime) -> datetime:
    if not isinstance(value, str):
        raise FrameRejected("bad_timestamp", "ts must be an ISO-8601 string")
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FrameRejected("bad_timestamp", f"unparseable ts {value!r}") from exc
    if ts.tzinfo is None:
        raise FrameRejected("bad_timestamp", "ts must carry a UTC offset")
    ts = ts.astimezone(UTC)
    if ts > now + MAX_FUTURE:
        raise FrameRejected("future_timestamp",
                            f"ts {value} is ahead of the server clock")
    if ts < now - MAX_PAST:
        raise FrameRejected("stale_timestamp",
                            f"ts {value} is more than {MAX_PAST.days} days old; "
                            "the node clock probably never synced")
    return ts


def parse_frame(doc: Mapping[str, Any], now: datetime | None = None) -> Frame:
    """Validate one node frame. Raises FrameRejected with a stable `code`."""
    now = now or datetime.now(UTC)
    if not isinstance(doc, Mapping):
        raise FrameRejected("bad_type", "frame must be a JSON object")
    if doc.get("schema") != SCHEMA:
        raise FrameRejected("unknown_schema",
                            f"expected schema {SCHEMA!r}, got {doc.get('schema')!r}")
    node = doc.get("node")
    if not isinstance(node, str) or not 0 < len(node) <= 32 \
            or not all(c.isalnum() or c in "-_" for c in node):
        raise FrameRejected("bad_node", "node must be 1-32 chars of [A-Za-z0-9_-]")
    seq = doc.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise FrameRejected("bad_seq", "seq must be a non-negative integer")
    ts = _parse_ts(doc.get("ts"), now)

    raw_in = doc.get("raw") or {}
    raw = {k: _num(raw_in.get(k), f"raw.{k}", 0.0, MASS_CEILING) for k in MASS}
    counts_in = doc.get("counts") or {}
    counts = {k: _num(counts_in.get(k), f"counts.{k}", 0.0, 1e7)
              for k in COUNT_BINS}
    met_in = doc.get("met") or {}
    met = {
        "rh": _num(met_in.get("rh"), "met.rh", 0.0, 100.0),
        "temp_c": _num(met_in.get("temp_c"), "met.temp_c", -40.0, 85.0),
        "pressure_hpa": _num(met_in.get("pressure_hpa"), "met.pressure_hpa",
                             300.0, 1100.0),
        "wind_speed_ms": _num(met_in.get("wind_speed_ms"),
                              "met.wind_speed_ms", 0.0, 80.0),
        "wind_dir_deg": _num(met_in.get("wind_dir_deg"), "met.wind_dir_deg",
                             0.0, 360.0),
    }
    health = doc.get("health", 0)
    if isinstance(health, bool) or not isinstance(health, int) \
            or not 0 <= health <= 255:
        raise FrameRejected("bad_health", "health must be a byte")
    battery = _num(doc.get("battery_mv"), "battery_mv", 0.0, 10000.0)
    uptime = _num(doc.get("uptime_s"), "uptime_s", 0.0, 4.3e9)

    return Frame(
        node=node, seq=seq, ts=ts, raw=raw, counts=counts, met=met,
        health=health,
        battery_mv=None if battery is None else int(battery),
        uptime_s=None if uptime is None else int(uptime),
        flags=tuple(suspect_flags(raw, met, health, doc)),
    )


def suspect_flags(raw: Mapping[str, float | None],
                  met: Mapping[str, float | None], health: int,
                  doc: Mapping[str, Any]) -> list[str]:
    """Reasons to keep a frame but not trust it."""
    flags: list[str] = []
    mass = [raw[k] for k in MASS]
    if all(v is not None for v in mass) and all(v == 0.0 for v in mass):
        # A dead optical bench reports a plausible zero. See firmware.
        flags.append("all_zero")
    if raw["pm25"] is not None and raw["pm10"] is not None \
            and raw["pm25"] > raw["pm10"] * 1.05 + 1.0:
        flags.append("pm25_exceeds_pm10")
    if raw["pm1"] is not None and raw["pm25"] is not None \
            and raw["pm1"] > raw["pm25"] * 1.05 + 1.0:
        flags.append("pm1_exceeds_pm25")
    counts = [doc.get("counts", {}).get(k) for k in COUNT_BINS] \
        if isinstance(doc.get("counts"), Mapping) else []
    if len(counts) == len(COUNT_BINS) and all(isinstance(c, (int, float)) for c in counts) \
            and any(a < b for a, b in zip(counts, counts[1:])):
        # Cumulative counts cannot rise with size; a rise means a mis-parsed
        # frame, and the differential bins built from it would be negative.
        flags.append("counts_not_cumulative")
    if met["rh"] is None:
        flags.append("no_humidity")
    elif met["rh"] >= 95.0:
        flags.append("saturated_inlet")
    if not health & HEALTH_BITS["sps_ok"]:
        flags.append("sps_down")
    if health & HEALTH_BITS["tamper"] or doc.get("tamper") is True:
        flags.append("tamper")
    if health & HEALTH_BITS["low_power"]:
        flags.append("low_power")
    return flags
