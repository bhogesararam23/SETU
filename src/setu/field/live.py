"""The loop that keeps a deployment current.

One thread, one cycle at a time. A cycle that raises is recorded and the loop
carries on: a service that dies at the first malformed upstream response is a
service that is down during the episode someone cared about. The next cycle
starts from the store, so there is nothing to recover.
"""

from __future__ import annotations

import logging
import threading
import traceback

from .cycle import FieldRunner
from .store import Store

log = logging.getLogger("setu.field")


class LiveLoop:
    def __init__(self, runner: FieldRunner, store: Store, every_minutes: float,
                 retention_days: float | None = None,
                 webhook: tuple[str, str] | None = None):
        self.runner, self.store = runner, store
        self.every = every_minutes * 60.0
        self.retention_days = retention_days
        self.webhook = webhook
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.failures = 0

    def tick(self) -> dict:
        """One cycle plus upkeep. Never raises."""
        try:
            summary = self.runner.run_cycle()
            log.info("cycle ok nodes=%s dispatches=%s duration=%ss",
                     summary.get("nodes_reporting"), summary.get("new_dispatches"),
                     summary.get("duration_s"))
            if self.webhook:
                from .notify import deliver_due
                deliver_due(self.store, *self.webhook)
            if self.retention_days:
                self.store.prune_readings(self.retention_days)
            return summary
        except Exception as exc:  # noqa: BLE001 - the loop must outlive a bad cycle
            self.failures += 1
            log.error("cycle failed: %s\n%s", exc, traceback.format_exc())
            failed = {"error": f"{type(exc).__name__}: {exc}", "failed": True,
                      "warnings": ["the cycle raised; see the service log"]}
            self.store.record_cycle(failed)
            return failed

    def _run(self) -> None:
        while not self._stop.is_set():
            self.tick()
            self._stop.wait(self.every)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="setu-live",
                                            daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
