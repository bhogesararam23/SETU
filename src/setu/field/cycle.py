"""One pass of the live service: frames in, dispatches out.

A cycle is stateless on purpose. It rebuilds the response engine by replaying
the last `replay_hours` of observations in order, so a restart, a crash or a
second worker produces the same dispatches with the same ids, and the store's
idempotent insert turns a repeat into a no-op. The only state that crosses
cycles is the database and the fitted models.

What the cycle will not do is pretend. A node with no reference series is
calibrated provisionally and its interval is wide; a node with no number bins
is not attributed; a node whose gain is an outlier or whose frames are mostly
flagged is left out of the response and listed with the reason.
"""

from __future__ import annotations

import dataclasses
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..attribute import ABSTAIN, build_features
from ..calibrate.drift import CusumMonitor
from ..config import Site, load_action_table, load_site
from ..errors import SetuError
from ..io import openmeteo as om
from ..io.cache import HttpCache
from ..respond import Observation, ResponseEngine
from ..twin import growth_factor
from . import models
from .aggregate import to_hourly, to_model_bins
from .store import Store

#: Humidity exponent shared with the firmware and the twin. If this moves, all
#: three move together.
HYGROSCOPIC_B = 0.20
GASES = ("co", "no2", "o3", "so2")


@dataclasses.dataclass(frozen=True)
class FieldConfig:
    site: str = "rajkot"
    state_dir: Path = Path("var")
    threshold: float = 15.0
    #: How much history the engine replays. Must exceed the persistence window
    #: plus the longest dwell the gates enforce.
    replay_hours: int = 48
    #: Hours of background and frames read for features (the rolling baselines
    #: in the attribution features need a week).
    feature_hours: int = 24 * 8
    #: Days of background fetched per cycle (cached for six hours upstream).
    background_days: int = 14
    min_frames_per_hour: int = 3
    #: Interval half-width of a provisionally calibrated node, as a fraction of
    #: its value, with a floor in ug/m3.
    provisional_sigma_frac: float = 0.25
    provisional_sigma_floor: float = 3.0
    #: A node more than this far from the network median is not acted on.
    gain_outlier: float = 1.6
    #: Minimum good hours in the replay window before a node can trigger.
    min_node_hours: int = 12
    #: Queue a webhook delivery with every new dispatch.
    notify: bool = False
    #: A dispatch whose trigger is older than this when it is created is flagged
    #: late (evidence.late) and is not queued for notification: the event it names
    #: has already passed, which a crew should not be paged about (X018).
    late_after_hours: float = 6.0


def _local(index: pd.DatetimeIndex, site: Site) -> pd.DatetimeIndex:
    """Site-clock, timezone-naive: the convention the background uses."""
    if index.tz is None:
        return index
    return index.tz_convert(site.timezone).tz_localize(None)


def _utc(ts: pd.Timestamp, site: Site) -> pd.Timestamp:
    return ts.tz_localize(site.timezone).tz_convert("UTC")


def _background(site: Site, cfg: FieldConfig, cache: HttpCache
                ) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Recent real background, or None with the reason it is unavailable."""
    try:
        df, prov = om.load_hourly(site, cache,
                                  past_days=min(cfg.background_days, 92),
                                  forecast_days=0)
    except SetuError as exc:
        return None, {"available": False, "error": str(exc)}
    return df, {"available": True, "hours": int(len(df)),
                "end": str(df.index[-1]),
                "stale_responses": int(df.attrs.get("stale_responses", 0)),
                "fingerprint": df.attrs.get("fingerprint")}


def _node_frame(hourly_utc: pd.DataFrame, bg: pd.DataFrame, site: Site
                ) -> pd.DataFrame:
    """The raw frame the models expect: the node's channels on the site clock,
    with the regional gases and any missing weather taken from the background.
    """
    raw = to_model_bins(hourly_utc)
    raw.index = _local(raw.index, site)
    raw = raw.loc[raw.index.isin(bg.index)]
    for gas in GASES:
        raw[gas] = bg[gas].reindex(raw.index)
    for col in ("rh", "temp_c", "wind_speed_ms", "wind_dir_deg"):
        raw[col] = raw[col].fillna(bg[col].reindex(raw.index))
    return raw


def _provisional(raw: pd.DataFrame, gain: float, cfg: FieldConfig
                 ) -> pd.DataFrame:
    g = growth_factor(raw["rh"].fillna(50.0), HYGROSCOPIC_B)
    value = (raw["pm25"] / g * gain).clip(lower=0.0)
    sigma = np.maximum(value * cfg.provisional_sigma_frac,
                       cfg.provisional_sigma_floor)
    z = 1.2816
    return pd.DataFrame({"value": value, "low": (value - z * sigma).clip(lower=0.0),
                         "high": value + z * sigma, "sigma": sigma},
                        index=raw.index)


class FieldRunner:
    def __init__(self, store: Store, cfg: FieldConfig | None = None,
                 cache: HttpCache | None = None):
        self.store = store
        self.cfg = cfg or FieldConfig()
        self.site = load_site(self.cfg.site)
        self.table = load_action_table()
        self.cache = cache or HttpCache()
        self._cal_models: dict[str, tuple[int, Any]] = {}
        self._attr: dict | None = None
        self._created: set[str] = set()
        self._late = self._superseded = 0

    # ----------------------------------------------------------- calibration
    def _calibrate(self, node: str, raw: pd.DataFrame, peers: list[pd.DataFrame]
                   ) -> tuple[pd.DataFrame, dict[str, Any]]:
        ref = models.load_reference(self.cfg.state_dir, node)
        if ref is not None and len(ref) >= 240:
            cached = self._cal_models.get(node)
            if cached is None or len(ref) - cached[0] >= 24:
                try:
                    model = models.fit_node_calibration(raw, ref)
                    self._cal_models[node] = (len(ref), model)
                except SetuError:
                    model = None
            else:
                model = cached[1]
            if model is not None:
                cal = model.predict(raw)
                resid = (cal["value"] - ref.reindex(cal.index)).dropna()
                drift = CusumMonitor().feed(resid.to_numpy(), resid.index) \
                    if len(resid) > 24 else []
                return cal, {"state": "calibrated", "reference": "monitor",
                             "n_train": model.n_train,
                             "drift_alarms": len(drift)}
        g = growth_factor(raw["rh"].fillna(50.0), HYGROSCOPIC_B)
        corrected = pd.DataFrame({"pm25": raw["pm25"] / g}, index=raw.index)
        gain = models.provisional_gain(corrected, peers)
        return (_provisional(raw, gain, self.cfg),
                {"state": "provisional", "reference": None, "gain": round(gain, 3),
                 "drift_alarms": 0})

    # ------------------------------------------------------------- one cycle
    def run_cycle(self, now: datetime | None = None) -> dict[str, Any]:
        t0 = time.monotonic()
        now = now or datetime.now(UTC)
        self._created: set[str] = set()
        self._late = self._superseded = 0
        cfg, site = self.cfg, self.site
        summary: dict[str, Any] = {"started": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                   "threshold_ugm3": cfg.threshold,
                                   "nodes": {}, "warnings": []}

        bg, bg_info = _background(site, cfg, self.cache)
        summary["background"] = bg_info
        if bg is None:
            summary["warnings"].append(
                "no background available: gases and fallback weather are "
                "missing, so no node can be attributed this cycle")
            return self._finish(summary, t0)

        since = now - timedelta(hours=cfg.feature_hours)
        hourly: dict[str, pd.DataFrame] = {}
        for node in self.store.nodes():
            h = to_hourly(self.store.readings(node, since, now),
                          cfg.min_frames_per_hour, site.timezone)
            if not h.empty:
                hourly[node] = h
        summary["nodes_reporting"] = len(hourly)
        if not hourly:
            summary["warnings"].append("no node reported a usable hour")
            return self._finish(summary, t0)

        raws = {n: _node_frame(h, bg, site) for n, h in hourly.items()}
        raws = {n: r for n, r in raws.items() if len(r)}
        corrected = {n: pd.DataFrame({"pm25": r["pm25"] / growth_factor(
            r["rh"].fillna(50.0), HYGROSCOPIC_B)}) for n, r in raws.items()}

        if self._attr is None:
            self._attr = models.load_attribution(cfg.state_dir, bg, site)
        clf = self._attr["classifier"]
        summary["attribution_model"] = self._attr["meta"]

        engine = ResponseEngine(self.table)
        replay_from = pd.Timestamp(bg.index[-1]) - pd.Timedelta(hours=cfg.replay_hours)
        observations: list[Observation] = []
        for node, raw in raws.items():
            peers = [c for k, c in corrected.items() if k != node]
            cal, state = self._calibrate(node, raw, peers)
            info: dict[str, Any] = {**state, "hours": int(len(raw))}
            summary["nodes"][node] = info
            window = raw.index >= replay_from
            if int(window.sum()) < cfg.min_node_hours:
                info["excluded"] = "too_few_hours"
                continue
            if state.get("gain") is not None and not (
                    1 / cfg.gain_outlier <= state["gain"] <= cfg.gain_outlier):
                info["excluded"] = "gain_outlier"
                continue
            if state["drift_alarms"]:
                info["excluded"] = "quarantined_drift"
                continue
            if not bool(raw["has_counts"].astype(bool).iloc[-24:].all()):
                info["attribution"] = "unavailable_no_number_bins"
                continue
            post = clf.attribute(build_features(raw), node=node,
                                 min_posterior=self.table.gates.min_source_posterior)
            by_time = {a.at: a for a in post}
            for ts in raw.index[window]:
                attr = by_time.get(ts)
                if attr is None or np.isnan(cal.loc[ts, "value"]):
                    continue
                spread = dict(attr.posterior)
                if attr.top == ABSTAIN:
                    spread = {attr.top: 1.0}
                pm10 = max(float(raw.loc[ts, "pm10"]), 1e-6)
                observations.append(Observation(
                    node=node, at=ts, value=float(cal.loc[ts, "value"]),
                    sigma=float(cal.loc[ts, "sigma"]), posterior=spread,
                    threshold=cfg.threshold,
                    coarse_ratio=float(np.clip((pm10 - raw.loc[ts, "pm25"]) / pm10, 0, 1)),
                    wind_from_deg=float(raw.loc[ts, "wind_dir_deg"]),
                    low=float(cal.loc[ts, "low"]), high=float(cal.loc[ts, "high"])))
            info["attribution"] = "ok"
            info["calibration_state"] = state["state"]

        observations.sort(key=lambda o: (o.at, o.node))
        marker = self._high_water()
        new_dispatches, new_supp = 0, []
        for obs in observations:
            out = engine.update(obs)
            at_utc = _utc(obs.at, site)
            if hasattr(out, "lever"):
                new_dispatches += self._persist(out, obs, state_of=summary["nodes"],
                                                at_utc=at_utc, now=now)
            elif marker is None or at_utc > marker:
                new_supp.append({**out.as_dict(), "at": at_utc})
        self.store.add_suppressions(new_supp)
        if observations:
            self._set_high_water(max(_utc(o.at, site) for o in observations))
        summary.update(observations=len(observations),
                       new_dispatches=new_dispatches,
                       late_dispatches=self._late, superseded_dispatches=self._superseded,
                       suppressed_new=len(new_supp))
        return self._finish(summary, t0)

    # ---------------------------------------------------------------- helpers
    def _persist(self, action, obs: Observation, state_of: dict, at_utc, now=None) -> int:
        """Store an engine action under a stable id, reconciling earlier cycles.

        The replay makes the engine the source of truth for the events inside its
        window, but earlier cycles may have issued dispatches from incomplete data.
        Inside one dwell a lever can fire only once, so an existing dispatch for the
        same node and lever with a different id is stale by construction:

        * one a human has acted on (approved or beyond) is left alone and no second
          dispatch is created;
        * one still pending from an earlier cycle is superseded (kept, marked, with
          an audit event) by the new one;
        * one created earlier in this very cycle is left alone, as before.

        A dispatch created more than `late_after_hours` after its trigger is flagged
        late and not queued for notification (X018).
        """
        at = at_utc.strftime("%Y%m%dT%H%MZ")
        d = action.as_dict()
        d["id"] = f"{action.node}-{action.lever}-{at}"
        d["dispatched_at"] = at_utc
        if d.get("recheck_at"):
            d["recheck_at"] = _utc(pd.Timestamp(d["recheck_at"]), self.site)
        d["evidence"] = {**d["evidence"],
                         "provenance": "field",
                         "calibration": state_of.get(action.node, {}).get("state"),
                         "value_low": obs.low, "value_high": obs.high}
        late = False
        if now is not None:
            age_h = (pd.Timestamp(now) - pd.Timestamp(at_utc)).total_seconds() / 3600.0
            late = age_h > self.cfg.late_after_hours
            if late:
                d["evidence"]["late"] = {"age_hours": round(age_h, 2),
                                         "threshold_hours": self.cfg.late_after_hours}
        dwell = pd.Timedelta(self.table.gates.min_dwell_minutes, unit="min")
        stale: list[str] = []
        for open_ in self.store.dispatches("pending") + self.store.dispatches("approved"):
            if open_["node"] != action.node or open_["lever"] != action.lever:
                continue
            if open_["id"] == d["id"] or abs(at_utc - pd.Timestamp(open_["dispatched_at"])) >= dwell:
                continue
            if open_["status"] == "approved" or open_["id"] in self._created:
                return 0                       # a human acted, or this cycle already issued one
            stale.append(open_["id"])
        created = self.store.add_dispatch(d, notify=self.cfg.notify and not late)
        if created:
            self._created.add(d["id"])
            self._late += int(late)
            for old in stale:
                if self.store.supersede(old, d["id"], "a later cycle produced a different "
                                                      "dispatch for this node and lever"):
                    self._superseded += 1
        return int(created)

    def _high_water(self) -> pd.Timestamp | None:
        last = self.store.last_cycle()
        return None if not last or not last.get("high_water") \
            else pd.Timestamp(last["high_water"])

    def _set_high_water(self, ts: pd.Timestamp) -> None:
        self._pending_high_water = ts

    def _finish(self, summary: dict[str, Any], t0: float) -> dict[str, Any]:
        summary["duration_s"] = round(time.monotonic() - t0, 2)
        hw = getattr(self, "_pending_high_water", None)
        prior = self._high_water()
        summary["high_water"] = str(hw if hw is not None else prior) \
            if (hw is not None or prior is not None) else None
        self.store.record_cycle(summary)
        return summary
