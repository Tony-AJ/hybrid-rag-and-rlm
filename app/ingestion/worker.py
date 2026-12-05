"""In-process ingestion worker (ADR-0004): one thread draining the job table.

One worker matches the single graph writer. On start, jobs a crash left in
`processing` go back to `pending`. An upload wakes the worker; otherwise it polls.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from app.ingestion.service import IngestionService

log = logging.getLogger("app.ingestion.worker")


class Worker:
    def __init__(self, service: IngestionService, poll_s: float = 2.0):
        self.service = service
        self.poll_s = poll_s
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        service.on_job = self._wake.set

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        recovered = self.service.repos.jobs.recover()
        if recovered:
            log.info("requeued %d interrupted jobs", len(recovered))
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ingestion-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = self.service.run_next()
            except Exception:  # never let one bad job stop the worker
                log.exception("ingestion worker step failed")
                job = None
            if job is None:
                self._wake.wait(self.poll_s)
                self._wake.clear()
