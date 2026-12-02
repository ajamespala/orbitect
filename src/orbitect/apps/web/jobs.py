"""A small in-memory queue that runs long computations in the background.

A solve takes from a few seconds to a minute, and measuring a family of orbits a
few seconds: too long to hold a web request open. The API hands each one to a
:class:`JobQueue` as a :class:`Task` and lets the client poll.

A task has a kind (``"solve"``, ``"family"``), the request that poses it and a
function that runs it to a JSON document. One worker thread runs tasks one at a
time, so two never compete for the CPU. Each runs under a time limit and reports
progress. Asking again for a request that is queued, running or done returns the
same job, which makes a repeated request free. Finished jobs are kept up to a
limit and the oldest are dropped first.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from orbitect.apps.documents import (
    family_document,
    family_request_document,
    mission_document,
    solve_document,
    study_document,
    study_request_document,
)
from orbitect.apps.missions import (
    DEFAULT_MEMBERS,
    MAX_MEMBERS_RANGE,
    FamilyRibbon,
    Mission,
    MissionError,
    MissionResult,
    Progress,
    browse_family,
    family_infos,
    fly,
)
from orbitect.apps.study import (
    DEFAULT_STARTS,
    DEFAULT_TUBE_DAYS,
    OrbitStudy,
    check_request,
    study_orbit,
)

__all__ = [
    "Browser",
    "Job",
    "JobQueue",
    "QueueFullError",
    "Solver",
    "Studier",
    "Task",
    "family_task",
    "solve_task",
    "study_task",
]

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


class Browser(Protocol):
    """Anything that prepares a family the way ``browse_family`` does."""

    def __call__(
        self,
        family_id: str,
        *,
        source: str = ...,
        branch: Sequence[int] = ...,
        max_members: int = ...,
        progress: Callable[[Progress], None] | None = ...,
        time_limit_s: float | None = ...,
    ) -> FamilyRibbon:
        """Measure the family's orbits, reporting progress, within the time limit."""
        ...


@dataclass(frozen=True)
class Task:
    """One piece of work for the queue.

    Attributes
    ----------
    kind : str
        What sort of work: ``"solve"`` or ``"family"``.
    request : dict
        The request that poses it, as JSON. Two tasks of one kind with equal
        requests are the same work.
    run : callable
        ``run(progress, time_limit_s)`` does the work and returns the result as
        a JSON document. It calls ``progress`` with a :class:`Progress` as it
        goes and gives up, raising a :class:`MissionError`, at the time limit.
    """

    kind: str
    request: dict[str, Any]
    run: Callable[[Callable[[Progress], None], float], dict[str, Any]]

    @property
    def key(self) -> tuple[str, str]:
        """What makes two tasks the same work."""
        return self.kind, json.dumps(self.request, sort_keys=True)


def solve_task(mission: Mission, solver: Solver = fly) -> Task:
    """Return the task that solves a mission to an ``orbitect.solve/1`` document."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        return solve_document(solver(mission, progress=progress, time_limit_s=time_limit_s))

    return Task("solve", mission_document(mission), run)


def family_task(
    family_id: str,
    browser: Browser = browse_family,
    *,
    source: str = "catalog",
    branch: Sequence[int] = (),
    max_members: int = DEFAULT_MEMBERS,
) -> Task:
    """Return the task that measures a family to an ``orbitect.family/1`` document.

    Parameters
    ----------
    family_id : str
        A family's id.
    browser : Browser
        What measures the family.
    source, branch, max_members
        As for :func:`orbitect.apps.missions.browse_family`.

    Raises
    ------
    MissionError
        If there is no family with that id, or it cannot be had from that source.
    """
    infos = family_infos()
    if family_id not in infos:
        raise MissionError("unknown_family", f"There is no orbit family named {family_id!r}.")
    if source == "computed" and not infos[family_id].computable:
        raise MissionError(
            "not_computable",
            f"The {infos[family_id].label} can be shown from the catalog only: the engine "
            "does not yet build this family from the model.",
        )
    if source == "catalog" and branch:
        raise MissionError(
            "invalid_value", "Branch points belong to a family computed from the model."
        )
    low, high = MAX_MEMBERS_RANGE
    if source == "computed" and not low <= max_members <= high:
        raise MissionError("invalid_value", f"A family can have between {low} and {high} orbits.")

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        ribbon = browser(
            family_id,
            source=source,
            branch=branch,
            max_members=max_members,
            progress=progress,
            time_limit_s=time_limit_s,
        )
        return family_document(ribbon)

    return Task("family", family_request_document(family_id, source, branch, max_members), run)


class Studier(Protocol):
    """Anything that studies an orbit the way :func:`study_orbit` does."""

    def __call__(
        self,
        state_nd: Sequence[float],
        period_nd: float,
        *,
        label: str = ...,
        tube_days: float = ...,
        starts: int = ...,
        progress: Callable[[Progress], None] | None = ...,
        time_limit_s: float | None = ...,
    ) -> OrbitStudy:
        """Study the orbit through a state on it, to an :class:`OrbitStudy`."""
        ...


def study_task(
    state_nd: Sequence[float],
    period_nd: float,
    studier: Studier = study_orbit,
    *,
    label: str = "This orbit",
    tube_days: float = DEFAULT_TUBE_DAYS,
    starts: int = DEFAULT_STARTS,
    family: str | None = None,
    member: int | None = None,
) -> Task:
    """Return the task that studies one orbit to an ``orbitect.study/1`` document.

    Parameters
    ----------
    state_nd, period_nd
        A state on the orbit, nondimensional, rotating frame, and its period.
    studier : Studier
        What does the work.
    label, tube_days, starts
        As for :func:`orbitect.apps.study.study_orbit`.
    family, member
        Where the orbit came from, if from a family; carried in the request.
    """
    check_request(tube_days, starts)
    request = study_request_document(
        state_nd,
        period_nd,
        label=label,
        tube_days=tube_days,
        starts=starts,
        family=family,
        member=member,
    )

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        study = studier(
            state_nd,
            period_nd,
            label=label,
            tube_days=tube_days,
            starts=starts,
            progress=progress,
            time_limit_s=time_limit_s,
        )
        return study_document(study, request)

    return Task("study", request, run)


class QueueFullError(RuntimeError):
    """Too many jobs are already waiting."""


class _StoppedError(Exception):
    """Raised inside a task to abandon it when the queue closes."""


@dataclass
class Job:
    """One task and where it stands.

    Attributes
    ----------
    id : str
        Opaque identifier.
    task : Task
        The work.
    status : str
        ``"queued"``, ``"running"``, ``"done"`` or ``"failed"``.
    progress : Progress or None
        The latest update from the work.
    result : dict or None
        The result document, once done.
    error : dict or None
        ``{"code", "message"}`` in plain words, if failed.
    """

    id: str
    task: Task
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
            "kind": self.task.kind,
            "status": self.status,
            "request": self.task.request,
            "progress": None if self.progress is None else asdict(self.progress),
            "elapsed_s": elapsed,
            "result": self.result,
            "error": self.error,
        }


class JobQueue:
    """Run tasks one at a time in a background thread.

    Parameters
    ----------
    time_limit_s : float
        Longest a task may run, in seconds.
    max_waiting : int
        Most jobs that may be queued or running at once.
    max_kept : int
        Most finished jobs remembered.
    """

    def __init__(
        self,
        *,
        time_limit_s: float = 180.0,
        max_waiting: int = 8,
        max_kept: int = 32,
    ) -> None:
        self._time_limit_s = time_limit_s
        self._max_waiting = max_waiting
        self._max_kept = max_kept
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orbitect-job")

    def submit(self, task: Task) -> Job:
        """Queue a task, or return the job already covering the same work.

        Raises
        ------
        QueueFullError
            If too many jobs are already waiting.
        """
        with self._lock:
            for job in self._jobs.values():
                if job.task.key == task.key and job.status != FAILED:
                    return job
            if sum(job.active for job in self._jobs.values()) >= self._max_waiting:
                raise QueueFullError("too many jobs are waiting")
            job = Job(uuid.uuid4().hex, task)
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
        """Stop accepting work, drop queued jobs and abandon the running one.

        The running job stops at its next progress update, so shutting down does
        not wait out a long computation.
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
            result = job.task.run(progress, self._time_limit_s)
        except MissionError as failure:
            error = {"code": failure.code, "message": failure.message}
        except _StoppedError:
            error = {
                "code": "stopped",
                "message": "The server shut down before the work finished.",
            }
        except Exception:
            _LOG.exception("%s job %s stopped unexpectedly", job.task.kind, job.id)
            error = {
                "code": "internal_error",
                "message": "The work stopped unexpectedly. The server log has the details.",
            }
        with self._lock:
            job.result, job.error = result, error
            job.status = DONE if error is None else FAILED
            job.finished = time.monotonic()
            self._forget_old()
