"""A small in-memory queue that runs solves in the background.

A solve takes from a few seconds to a minute, too long to hold a web request
open. The API hands each one to a :class:`JobQueue` and lets the client poll.

One worker thread runs solves one at a time, so two never compete for the CPU.
Asking again for a mission that is queued, running or done returns the same job,
which makes a repeated request free. Finished jobs are kept up to a limit and the
oldest are dropped first.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from orbitect.apps.documents import mission_document, solve_document
from orbitect.apps.missions import Mission, MissionError, MissionResult, Progress, fly

__all__ = ["Job", "JobQueue", "QueueFullError", "Solver"]

_LOG = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED = "queued", "running", "done", "failed"


class Solver(Protocol):
    """Anything that solves a mission the way :func:`orbitect.apps.missions.fly` does."""

    def __call__(
        self,
        mission: Mission,
        *,
        progress: Callable[[Progress], None] | None = ...,
        time_limit_s: float | None = ...,
    ) -> MissionResult:
        """Solve the mission, reporting progress, within the time limit."""
        ...


class QueueFullError(RuntimeError):
    """Too many solves are already waiting."""


class _StoppedError(Exception):
    """Raised inside a solve to abandon it when the queue closes."""


@dataclass
class Job:
    """One solve and where it stands.

    Attributes
    ----------
    id : str
        Opaque identifier.
    mission : Mission
        What is being solved.
    status : str
        ``"queued"``, ``"running"``, ``"done"`` or ``"failed"``.
    progress : Progress or None
        The latest update from the solve.
    result : dict or None
        The ``orbitect.solve/1`` document, once done.
    error : dict or None
        ``{"code", "message"}`` in plain words, if failed.
    """

    id: str
    mission: Mission
    status: str = QUEUED
    progress: Progress | None = None
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    created: float = field(default_factory=time.monotonic)
    started: float | None = None
    finished: float | None = None

    @property
    def active(self) -> bool:
        """True while the job is waiting or running."""
        return self.status in (QUEUED, RUNNING)

    def document(self) -> dict[str, Any]:
        """Return the job as the API sends it."""
        elapsed = None
        if self.started is not None:
            elapsed = (self.finished or time.monotonic()) - self.started
        return {
            "id": self.id,
            "status": self.status,
            "request": mission_document(self.mission),
            "progress": None if self.progress is None else asdict(self.progress),
            "elapsed_s": elapsed,
            "result": self.result,
            "error": self.error,
        }


class JobQueue:
    """Run solves one at a time in a background thread.

    Parameters
    ----------
    solver : Solver
        Solves a mission. Defaults to :func:`orbitect.apps.missions.fly`.
    time_limit_s : float
        Longest a solve may run, in seconds.
    max_waiting : int
        Most jobs that may be queued or running at once.
    max_kept : int
        Most finished jobs remembered.
    """

    def __init__(
        self,
        solver: Solver = fly,
        *,
        time_limit_s: float = 180.0,
        max_waiting: int = 8,
        max_kept: int = 32,
    ) -> None:
        self._solver = solver
        self._time_limit_s = time_limit_s
        self._max_waiting = max_waiting
        self._max_kept = max_kept
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orbitect-solve")

    def submit(self, mission: Mission) -> Job:
        """Queue a mission, or return the job already covering it.

        Raises
        ------
        QueueFullError
            If too many solves are already waiting.
        """
        with self._lock:
            for job in self._jobs.values():
                if job.mission == mission and job.status != FAILED:
                    return job
            if sum(job.active for job in self._jobs.values()) >= self._max_waiting:
                raise QueueFullError("too many solves are waiting")
            job = Job(uuid.uuid4().hex, mission)
            self._jobs[job.id] = job
            self._forget_old()
        self._worker.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        """Return a job by id, or None if it is unknown or has been dropped."""
        with self._lock:
            return self._jobs.get(job_id)

    def document(self, job: Job) -> dict[str, Any]:
        """Return a consistent snapshot of a job as the API sends it."""
        with self._lock:
            return job.document()

    def close(self) -> None:
        """Stop accepting work, drop queued solves and abandon the running one.

        The running solve stops at its next progress update, so shutting down does
        not wait out a long solve.
        """
        self._closed.set()
        self._worker.shutdown(wait=False, cancel_futures=True)

    def _forget_old(self) -> None:
        finished = [key for key, job in self._jobs.items() if not job.active]
        for key in finished[: max(0, len(finished) - self._max_kept)]:
            del self._jobs[key]

    def _run(self, job: Job) -> None:
        def progress(update: Progress) -> None:
            if self._closed.is_set():
                raise _StoppedError
            with self._lock:
                job.progress = update

        with self._lock:
            job.status, job.started = RUNNING, time.monotonic()
        result: dict[str, Any] | None = None
        error: dict[str, str] | None = None
        try:
            solved = self._solver(job.mission, progress=progress, time_limit_s=self._time_limit_s)
            result = solve_document(solved)
        except MissionError as failure:
            error = {"code": failure.code, "message": failure.message}
        except _StoppedError:
            error = {
                "code": "stopped",
                "message": "The server shut down before the solve finished.",
            }
        except Exception:
            _LOG.exception("solve %s stopped unexpectedly", job.id)
            error = {
                "code": "internal_error",
                "message": "The solver stopped unexpectedly. The server log has the details.",
            }
        with self._lock:
            job.result, job.error = result, error
            job.status = DONE if error is None else FAILED
            job.finished = time.monotonic()
            self._forget_old()
