"""Durable state for a running deployment: frames, dispatches, sign-offs, audit.

SQLite in WAL mode, because the deployment this targets is one municipal server,
not a cluster, and a file a clerk can copy is a backup strategy. Every write
that changes what an officer sees also writes an audit row in the same
transaction, so the trail cannot disagree with the state.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from ..errors import SetuError
from .schema import COUNT_BINS, MASS, Frame

DEFAULT_PATH = Path("var/setu.db")

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS readings (
    node TEXT NOT NULL, seq INTEGER NOT NULL, ts TEXT NOT NULL,
    pm1 REAL, pm25 REAL, pm4 REAL, pm10 REAL,
    "gt0.3" REAL, "gt0.5" REAL, "gt1.0" REAL, "gt2.5" REAL, "gt5.0" REAL, "gt10.0" REAL,
    rh REAL, temp_c REAL, pressure_hpa REAL, wind_speed_ms REAL, wind_dir_deg REAL,
    health INTEGER NOT NULL, battery_mv INTEGER, flags TEXT NOT NULL DEFAULT '',
    received_at TEXT NOT NULL,
    PRIMARY KEY (node, seq, ts)
);
CREATE INDEX IF NOT EXISTS readings_node_ts ON readings (node, ts);
CREATE TABLE IF NOT EXISTS dispatches (
    id TEXT PRIMARY KEY, node TEXT NOT NULL, source TEXT NOT NULL,
    lever TEXT NOT NULL, owner TEXT NOT NULL, priority REAL NOT NULL,
    dispatched_at TEXT NOT NULL, recheck_at TEXT,
    status TEXT NOT NULL DEFAULT 'pending', payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS dispatches_status ON dispatches (status, priority);
CREATE TABLE IF NOT EXISTS signoffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dispatch_id TEXT NOT NULL REFERENCES dispatches(id),
    actor TEXT NOT NULL, decision TEXT NOT NULL, note TEXT NOT NULL DEFAULT '', at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS suppressions (
    node TEXT NOT NULL, at TEXT NOT NULL, gate INTEGER NOT NULL,
    reason TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS suppressions_at ON suppressions (at);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, actor TEXT NOT NULL,
    event TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, summary TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT, dispatch_id TEXT NOT NULL,
    body TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
    next_try TEXT NOT NULL, delivered_at TEXT, last_error TEXT
);
"""

DECISIONS = ("approved", "rejected", "completed", "cancelled")
#: Status after each decision. Only `approved` leaves a dispatch open.
_STATUS_AFTER = {"approved": "approved", "rejected": "rejected",
                 "completed": "completed", "cancelled": "cancelled"}
#: Which transitions are legal. A completed crew cannot be un-approved.
_ALLOWED = {
    "pending": {"approved", "rejected", "cancelled"},
    "approved": {"completed", "cancelled"},
}


class StoreError(SetuError):
    pass


class UnknownDispatch(StoreError):
    pass


class IllegalTransition(StoreError):
    pass


def _outbox_body(action: Mapping[str, Any]) -> str:
    """The compact record a webhook receives: enough to act on, not the pack."""
    ev = action.get("evidence") or {}
    return json.dumps({
        "event": "dispatch.created",
        "dispatch": {k: (str(action[k]) if k.endswith("_at") and action.get(k)
                         else action.get(k))
                     for k in ("id", "node", "source", "lever", "owner",
                               "priority", "dispatched_at", "recheck_at",
                               "trigger_value", "trigger_sigma", "threshold",
                               "requires_signoff")},
        "posterior": ev.get("posterior"),
        "calibration": ev.get("calibration"),
    }, sort_keys=True, default=str)


def _iso(at: datetime | pd.Timestamp | str | None = None) -> str:
    if at is None:
        at = datetime.now(UTC)
    if isinstance(at, str):
        return at
    ts = pd.Timestamp(at)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False,
                                   isolation_level=None)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(_DDL)
            self._db.execute(
                "INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),))
            found = int(self._db.execute(
                "SELECT value FROM meta WHERE key='schema_version'").fetchone()[0])
            if found > SCHEMA_VERSION:
                self._db.close()
                raise StoreError(
                    f"{self.path} is schema {found}; this service understands "
                    f"up to {SCHEMA_VERSION}. Upgrade the service, do not "
                    "downgrade the database.")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            else:
                self._db.execute("COMMIT")

    # ----------------------------------------------------------------- audit
    def _audit(self, db: sqlite3.Connection, actor: str, event: str,
               detail: Mapping[str, Any]) -> None:
        db.execute("INSERT INTO audit (at, actor, event, detail) VALUES (?,?,?,?)",
                   (_iso(), actor, event, json.dumps(detail, sort_keys=True)))

    def audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "detail": json.loads(r["detail"])} for r in rows]

    # -------------------------------------------------------------- readings
    def add_frame(self, frame: Frame, actor: str | None = None,
                  received_at: datetime | pd.Timestamp | str | None = None
                  ) -> bool:
        """Store a frame. False when this (node, seq, ts) was already held.

        A node retries until it sees a 2xx, so a duplicate is the normal result
        of a lost acknowledgement and must be idempotent, not an error.

        `received_at` is the server time the frame arrived. Ingest leaves it
        unset (so it is now); a simulated replay can set it to the moment the
        node really sent the frame.
        """
        row = frame.as_row()
        cols = ["node", "seq", "ts", *MASS, *COUNT_BINS, "rh", "temp_c",
                "pressure_hpa", "wind_speed_ms", "wind_dir_deg", "health",
                "battery_mv", "flags"]
        sql = (f"INSERT OR IGNORE INTO readings ({','.join(chr(34)+c+chr(34) for c in cols)}, "
               f"received_at) VALUES ({','.join('?' * (len(cols) + 1))})")
        with self._tx() as db:
            cur = db.execute(sql, [row[c] for c in cols] + [_iso(received_at)])
            return cur.rowcount == 1

    def readings(self, node: str, since: datetime | str,
                 until: datetime | str | None = None) -> pd.DataFrame:
        """Frames for one node as a UTC-indexed frame, oldest first."""
        q = 'SELECT * FROM readings WHERE node=? AND ts>=?'
        args: list[Any] = [node, _iso(since)]
        if until is not None:
            q += " AND ts<?"
            args.append(_iso(until))
        with self._lock:
            df = pd.read_sql_query(q + " ORDER BY ts", self._db, params=args)
        if df.empty:
            return df.set_index(pd.DatetimeIndex([], tz="UTC", name="ts"))
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        return df.set_index("ts")

    def nodes(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._db.execute(
                "SELECT DISTINCT node FROM readings ORDER BY node")]

    def node_status(self, now: datetime | None = None,
                    stale_after: timedelta = timedelta(minutes=30)
                    ) -> list[dict[str, Any]]:
        now = now or datetime.now(UTC)
        day = _iso(now - timedelta(hours=24))
        out = []
        with self._lock:
            for node in self.nodes():
                last = self._db.execute(
                    "SELECT ts, seq, health, battery_mv, flags FROM readings "
                    "WHERE node=? ORDER BY ts DESC LIMIT 1", (node,)).fetchone()
                n24, lo, hi, bad = self._db.execute(
                    "SELECT COUNT(*), MIN(seq), MAX(seq), "
                    "SUM(flags != '') FROM readings WHERE node=? AND ts>=?",
                    (node, day)).fetchone()
                seen = pd.Timestamp(last["ts"])
                age = now - seen.to_pydatetime()
                out.append({
                    "node": node, "last_seen": last["ts"],
                    "age_seconds": int(age.total_seconds()),
                    "online": age <= stale_after,
                    "last_seq": last["seq"], "battery_mv": last["battery_mv"],
                    "health": last["health"],
                    "last_flags": [f for f in last["flags"].split(",") if f],
                    "frames_24h": n24 or 0, "flagged_24h": int(bad or 0),
                    # seq is monotonic per boot; a hole is a dropout, not a zero.
                    "missing_24h": max(0, (hi - lo + 1) - n24) if n24 else 0,
                })
        return out

    # ------------------------------------------------------------ dispatches
    def add_dispatch(self, action: Mapping[str, Any], notify: bool = False) -> bool:
        """Persist a dispatch once. False if the id already exists.

        With `notify`, the same transaction queues a delivery, so a dispatch
        can never exist without its notification or the reverse.
        """
        with self._tx() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO dispatches (id,node,source,lever,owner,"
                "priority,dispatched_at,recheck_at,payload,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (action["id"], action["node"], action["source"], action["lever"],
                 action["owner"], float(action.get("priority") or 0.0),
                 _iso(action["dispatched_at"]),
                 _iso(action["recheck_at"]) if action.get("recheck_at") else None,
                 json.dumps(action, sort_keys=True, default=str), _iso()))
            if cur.rowcount:
                self._audit(db, "system", "dispatch_created",
                            {"id": action["id"], "node": action["node"],
                             "lever": action["lever"]})
                if notify:
                    db.execute("INSERT INTO outbox (dispatch_id, body, next_try) "
                               "VALUES (?,?,?)",
                               (action["id"], _outbox_body(action),
                                "1970-01-01T00:00:00Z"))  # due at once
            return cur.rowcount == 1

    # ---------------------------------------------------------------- outbox
    def due_outbox(self, now: datetime | None = None, limit: int = 20,
                   max_attempts: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM outbox WHERE delivered_at IS NULL AND attempts<? "
                "AND next_try<=? ORDER BY id LIMIT ?",
                (max_attempts, _iso(now), limit)).fetchall()
        return [dict(r) for r in rows]

    def mark_delivered(self, outbox_id: int) -> None:
        with self._tx() as db:
            db.execute("UPDATE outbox SET delivered_at=?, last_error=NULL WHERE id=?",
                       (_iso(), outbox_id))

    def mark_failed(self, outbox_id: int, error: str, retry_at: datetime) -> None:
        with self._tx() as db:
            db.execute("UPDATE outbox SET attempts=attempts+1, last_error=?, "
                       "next_try=? WHERE id=?",
                       (error[:300], _iso(retry_at), outbox_id))

    def outbox_stats(self) -> dict[str, int]:
        with self._lock:
            row = self._db.execute(
                "SELECT SUM(delivered_at IS NOT NULL), SUM(delivered_at IS NULL AND attempts<8), "
                "SUM(delivered_at IS NULL AND attempts>=8) FROM outbox").fetchone()
        return {"delivered": row[0] or 0, "pending": row[1] or 0,
                "abandoned": row[2] or 0}

    def dispatch(self, dispatch_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._db.execute("SELECT * FROM dispatches WHERE id=?",
                                   (dispatch_id,)).fetchone()
            if row is None:
                raise UnknownDispatch(f"no dispatch {dispatch_id!r}")
            sign = self._db.execute(
                "SELECT actor, decision, note, at FROM signoffs "
                "WHERE dispatch_id=? ORDER BY id", (dispatch_id,)).fetchall()
        return {**{k: row[k] for k in row.keys() if k != "payload"},
                "evidence": json.loads(row["payload"]),
                "signoffs": [dict(s) for s in sign]}

    def dispatches(self, status: str | None = None, limit: int = 200
                   ) -> list[dict[str, Any]]:
        q = "SELECT id FROM dispatches"
        args: list[Any] = []
        if status:
            q += " WHERE status=?"
            args.append(status)
        q += " ORDER BY priority DESC, dispatched_at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            ids = [r[0] for r in self._db.execute(q, args)]
        return [self.dispatch(i) for i in ids]

    def supersede(self, old_id: str, new_id: str, reason: str = "") -> bool:
        """Mark a pending dispatch as replaced by a later one; never delete it.

        Only a `pending` dispatch can be superseded: once a human has approved,
        rejected or completed it, the system has no standing to replace it. The old
        row stays (status `superseded`, with the replacement's id in its payload)
        and the change is audited in the same transaction. Returns False when the
        old dispatch is not pending, so the caller can see that nothing happened.
        """
        with self._tx() as db:
            row = db.execute("SELECT status, payload FROM dispatches WHERE id=?",
                             (old_id,)).fetchone()
            if row is None:
                raise UnknownDispatch(f"no dispatch {old_id!r}")
            if row["status"] != "pending":
                return False
            payload = json.loads(row["payload"])
            payload["superseded_by"] = new_id
            payload["superseded_at"] = _iso()
            payload["superseded_reason"] = reason[:300]
            db.execute("UPDATE dispatches SET status='superseded', payload=? WHERE id=?",
                       (json.dumps(payload, sort_keys=True, default=str), old_id))
            self._audit(db, "system", "dispatch_superseded",
                        {"id": old_id, "by": new_id, "reason": reason[:300]})
        return True

    def sign_off(self, dispatch_id: str, actor: str, decision: str,
                 note: str = "") -> dict[str, Any]:
        """Record a human decision. Only legal transitions are accepted."""
        if decision not in DECISIONS:
            raise StoreError(f"decision must be one of {DECISIONS}")
        with self._tx() as db:
            row = db.execute("SELECT status FROM dispatches WHERE id=?",
                             (dispatch_id,)).fetchone()
            if row is None:
                raise UnknownDispatch(f"no dispatch {dispatch_id!r}")
            if decision not in _ALLOWED.get(row["status"], set()):
                raise IllegalTransition(
                    f"a {row['status']} dispatch cannot be {decision}")
            db.execute("UPDATE dispatches SET status=? WHERE id=?",
                       (_STATUS_AFTER[decision], dispatch_id))
            db.execute("INSERT INTO signoffs (dispatch_id,actor,decision,note,at) "
                       "VALUES (?,?,?,?,?)",
                       (dispatch_id, actor, decision, note[:500], _iso()))
            self._audit(db, actor, f"dispatch_{decision}",
                        {"id": dispatch_id, "note": note[:500]})
        return self.dispatch(dispatch_id)

    # ----------------------------------------------------------- suppression
    def add_suppressions(self, rows: list[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        with self._tx() as db:
            db.executemany(
                "INSERT INTO suppressions (node,at,gate,reason,detail) VALUES (?,?,?,?,?)",
                [(r["node"], _iso(r["at"]), int(r.get("gate", 0)), r["reason"],
                  r.get("detail", "")) for r in rows])
        return len(rows)

    def suppression_counts(self, since: datetime | str) -> dict[str, int]:
        with self._lock:
            return {r[0]: r[1] for r in self._db.execute(
                "SELECT reason, COUNT(*) FROM suppressions WHERE at>=? "
                "GROUP BY reason ORDER BY 2 DESC", (_iso(since),))}

    # ---------------------------------------------------------------- cycles
    def record_cycle(self, summary: Mapping[str, Any]) -> None:
        with self._tx() as db:
            db.execute("INSERT INTO cycles (at, summary) VALUES (?,?)",
                       (_iso(), json.dumps(summary, sort_keys=True, default=str)))

    def last_cycle(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT at, summary FROM cycles ORDER BY id DESC LIMIT 1").fetchone()
        return None if row is None else {"at": row["at"],
                                         **json.loads(row["summary"])}

    # ---------------------------------------------------------------- upkeep
    def prune_readings(self, older_than_days: float) -> int:
        cutoff = _iso(datetime.now(UTC) - timedelta(days=older_than_days))
        with self._tx() as db:
            n = db.execute("DELETE FROM readings WHERE ts<?", (cutoff,)).rowcount
            self._audit(db, "system", "readings_pruned",
                        {"older_than_days": older_than_days, "rows": n})
        return n

    def integrity(self) -> str:
        with self._lock:
            return self._db.execute("PRAGMA integrity_check").fetchone()[0]
