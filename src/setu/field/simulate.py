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

from typing import Iterator

import numpy as np
import pandas as pd

from .. import grid, twin
from ..config import Site

#: Twin number concentrations are per m^3; the PMS5003 reports per 0.1 L.
COUNT_SCALE = 1.0e4
BINS = ("0.3", "0.5", "1.0", "2.5", "5.0", "10.0")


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


def frames_for(hourly: pd.DataFrame, site: Site, node_count: int = 8,
               step_min: int = 5, seed: int = 20261010,
               end: pd.Timestamp | None = None, hours: int | None = None
               ) -> Iterator[dict]:
    """Yield node frames, oldest first, for `node_count` instrumented nodes.

    `hourly` is local-naive Open-Meteo background. Each hour of twin output is
    expanded to `60/step_min` frames with small independent jitter, which is
    what a real instrument's counting noise looks like at that cadence.
    """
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
        seq = 0
        for ts, row in raw.iterrows():
            base = ts.tz_localize(site.timezone).tz_convert("UTC")
            for k in range(per):
                seq += 1
                jit = 1.0 + 0.02 * rng.standard_normal()
                at = base + pd.Timedelta(minutes=k * step_min)
                yield {
                    "schema": "setu.node.v1", "node": f"{site.id}-{idx:02d}",
                    "seq": seq, "ts": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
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
