# Operations

What to do when the console, a node or the service looks wrong. Written for the
person on call, so each entry is a symptom, a check, and a fix.

## Reading the console

- **Provisional** on a dispatch means the node has no co-located reference. Its
  reading is humidity-corrected and harmonised to the network median, with a
  ±25% interval. Treat the *source* and the *trend* as the signal and the
  absolute number as approximate.
- **A dispatch is a recommendation.** Approving it records your decision and
  starts the lever's clock; nothing is sent to a crew by this system.
- **The gate ledger** lists every trigger that was refused and why. A long ledger
  with few dispatches is the system working as designed: persistence,
  uncertainty and dwell gates exist so an officer is not paged forty times a
  night.

## Symptoms

| Symptom | Check | Fix |
| --- | --- | --- |
| Node shows offline | `GET /api/v1/fleet`: `age_seconds`, `last_flags` | Power, Wi-Fi/4G, then the node's serial log. `low_power` in flags means battery; `tamper` means the enclosure was opened |
| Node online but never attributed | Cycle `nodes.<id>.attribution` | `unavailable_no_number_bins`: no PMS5003, or its frames fail the cumulative check. Basic-configuration nodes are coverage, not attribution, nodes |
| Node excluded: `gain_outlier` | Cycle `nodes.<id>.gain` | Sensor reads more than 1.6x off its peers: inlet fouled, fan failing, or a bad unit. Inspect and swap |
| Node excluded: `quarantined_drift` | Cycle `drift_alarms` | CUSUM saw its residual against the reference walk away. Recalibrate or replace |
| Gaps in `seq` (`missing_24h`) | Fleet view | A dropout, not a zero. A few are normal on a flaky link; many mean the buffer overflowed |
| 401 from a node | Server log, ingest | Wrong token or node id, or the fleet secret rotated |
| Frames rejected `stale_timestamp` | Ingest response `rejected[]` | Node clock never synced (NTP blocked). Fix the network path to NTP |
| No dispatches at all | `setu cycle`, `SETU_ACTION_LEVEL` | At the Indian 24 h limit (60) a clean season never breaches. That is the correct answer. Lower the level on purpose, not to see activity |
| `/readyz` 503 | `setu doctor` | Database failed its integrity check. Restore the last backup |
| Cycle `failed: true` | Service log, `setu doctor` | Usually an upstream outage: the background source is unreachable. The next cycle retries; nothing is lost |
| Webhook notices not arriving | `outbox` counts in `GET /readyz`; the receiver's signature check | Receiver must verify `X-Setu-Signature: sha256=HMAC(secret, body)`; failures retry for ~6 h, then are marked abandoned |

## Routine

- **Back up** the state volume (or `<state>/setu.db`; WAL mode makes a copy safe
  while running if you copy the `-wal` file with it, or use `sqlite3 .backup`).
- **Retention**: frames are pruned at `SETU_RETENTION_DAYS`; dispatches, sign-offs
  and the audit trail are never pruned.
- **Rotating the fleet secret** invalidates every node at once. Do it only if it
  leaked, and plan to reflash.
- **Upgrading**: stop, replace the image or `pip install`, start. The database
  schema is versioned in `meta`; a newer service refuses an older schema it does
  not understand rather than guessing.
- **Retraining attribution**: delete `<state>/models/attribution.joblib`. It is
  rebuilt on the next cycle, and rebuilt automatically when the signature file or
  scikit-learn version changes.

## When to distrust the system

- A season the twin never modelled (crop burning in a place it was not tuned
  for): attribution will abstain more, correctly, and may mislabel some hours.
- Any node with a dispatch history but no reference: its absolute concentrations
  are provisional.
- Before the first co-location campaign completes, nothing in this deployment is
  a compliance measurement. It is a screening and prioritisation tool.
