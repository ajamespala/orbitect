"""A small in-memory queue that runs long computations in the background.

A solve takes from a few seconds to a minute, and measuring a family of orbits a
few seconds: too long to hold a web request open. The API hands each one to a
:class:`JobQueue` as a :class:`Task` and lets the client poll.

A task has a kind (``"solve"``, ``"family"``, ``"manifold"``, ``"trade"``), the request that
poses it and a
function that runs it to a JSON document. One worker thread runs tasks one at a
time, so two never compete for the CPU. Each runs under a time limit and reports
progress. Asking again for a request that is queued, running or done returns the
same job, which makes a repeated request free. A job can be cancelled, which
gives the worker back for the next one. Finished jobs are kept up to a limit and
the oldest are dropped first.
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

import numpy as np

from orbitect.apps.documents import (
    carried_document,
    disposal_document,
    earth_document,
    error_details,
    family_document,
    family_request_document,
    gateway_document,
    keeping_document,
    learned_document,
    manifold_document,
    manifold_request_document,
    member_document,
    member_request_document,
    mission_document,
    orbit_transfer_document,
    problem_document,
    search_document,
    sizing_document,
    solve_document,
    sweep_document,
    trade_document,
    trade_request_document,
    transfers_document,
    transfers_request_document,
)
from orbitect.apps.missions import (
    DEFAULT_MEMBERS,
    MAX_MEMBERS_RANGE,
    ROUTE_KINDS,
    SHOOTING_GROWTH,
    Climb,
    EarthTrip,
    FamilyMember,
    FamilyRibbon,
    Mission,
    MissionError,
    MissionResult,
    OrbitPair,
    Progress,
    RouteTrade,
    Tubes,
    browse_family,
    carry_orbit,
    check_flight_days,
    check_shooting_growth,
    check_tubes,
    compare_routes,
    design_orbit_transfer,
    earth_trade,
    family_infos,
    family_orbits,
    find_from_learned,
    fly,
    fly_tubes,
    gateway_mission,
    keep_station,
    plan_disposal,
    search_routes,
    size_escape_engine,
    solve_climb,
    sweep_departures,
)
from orbitect.apps.transfers import FreeTransfers, check_transfer_request, find_free_transfers

__all__ = [
    "Browser",
    "Job",
    "JobQueue",
    "QueueFullError",
    "Solver",
    "Task",
    "family_task",
    "manifold_task",
    "member_task",
    "solve_task",
    "trade_task",
    "transfers_task",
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
    time_factor : float
        How many of the queue's time limits this kind of work may take. A trade
        is several solves and searches in a row, so it gets several.
    """

    kind: str
    request: dict[str, Any]
    run: Callable[[Callable[[Progress], None], float], dict[str, Any]]
    time_factor: float = 1.0

    @property
    def key(self) -> tuple[str, str]:
        """What makes two tasks the same work."""
        return self.kind, json.dumps(self.request, sort_keys=True)


def solve_task(mission: Mission, solver: Solver = fly) -> Task:
    """Return the task that solves a mission to an ``orbitect.solve/1`` document."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        return solve_document(solver(mission, progress=progress, time_limit_s=time_limit_s))

    # The electric engine is three solves in a row, the last one long, so it gets
    # three of the queue's time limits.
    factor = ELECTRIC_TIME_FACTOR if mission.engine == "electric" else 1.0
    # Solving again in the real solar system adds five to seven minutes.
    factor += REAL_SYSTEM_TIME_FACTOR if mission.real_system else 0.0
    # The Moon's measured gravity adds a solve of up to a few minutes at degree 16.
    factor += MOON_FIELD_TIME_FACTOR if mission.moon_field_degree else 0.0
    # The engine on or off is the throttled solve again and a phased one.
    factor += ON_OFF_TIME_FACTOR if mission.on_off else 0.0
    # A robust plan: margin solves, then two plans flown in 112 test cases each.
    factor += ROBUST_TIME_FACTOR if mission.robust else 0.0
    return Task("solve", mission_document(mission), run, time_factor=factor)


ELECTRIC_TIME_FACTOR = 3.0
"""How many of the queue's time limits a solve with the electric engine may take."""

REAL_SYSTEM_TIME_FACTOR = 3.0
"""How many more of the queue's time limits solving again in the real solar system may take."""

ROBUST_TIME_FACTOR = 4.0
"""How many more of the queue's time limits finding a robust plan may take."""

ON_OFF_TIME_FACTOR = 2.0
"""How many more of the queue's time limits solving again on or off may take."""

MOON_FIELD_TIME_FACTOR = 2.0
"""How many more of the queue's time limits solving again with the Moon's field may take."""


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


def manifold_task(
    state: Sequence[float],
    period_days: float,
    *,
    kind: str = "unstable",
    days: float = 120.0,
    starts: int = 24,
    name: str = "orbit",
    flier: Callable[..., Tubes] = fly_tubes,
) -> Task:
    """Return the task that flies an orbit's tubes to an ``orbitect.manifold/1`` document.

    The settings are those of :func:`orbitect.apps.missions.fly_tubes`.
    ``flier`` stands in for it in tests.

    Raises
    ------
    MissionError
        If a setting is out of range.
    """
    check_tubes(state, period_days, kind=kind, days=days, starts=starts)

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        tubes = flier(
            state,
            period_days,
            kind=kind,
            days=days,
            starts=starts,
            name=name,
            progress=progress,
            time_limit_s=time_limit_s,
        )
        return manifold_document(tubes)

    request = manifold_request_document(state, period_days, kind, days, starts, name)
    return Task("manifold", request, run)


def member_task(
    family_id: str,
    *,
    branch: Sequence[int] = (),
    max_members: int = DEFAULT_MEMBERS,
    arclength_nd: float | None = None,
    period_days: float | None = None,
    finder: Callable[..., list[FamilyMember]] = family_orbits,
) -> Task:
    """Return the task that finds orbits of a computed family between its members.

    The settings are those of :func:`orbitect.apps.missions.family_orbits`.
    ``finder`` stands in for it in tests.
    """
    request = member_request_document(
        family_id, branch, max_members, arclength_nd=arclength_nd, period_days=period_days
    )

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        orbits = finder(
            family_id,
            branch=branch,
            max_members=max_members,
            arclength_nd=arclength_nd,
            period_days=period_days,
            progress=progress,
            time_limit_s=time_limit_s,
        )
        return member_document(orbits, request)

    return Task("member", request, run)


def transfers_task(
    state: Sequence[float],
    period_days: float,
    family: str,
    *,
    days: float = 30.0,
    samples: int = 60,
    member: int | None = None,
    source: str = "catalog",
    finder: Callable[..., FreeTransfers] = find_free_transfers,
) -> Task:
    """Return the task that finds free transfers, to an ``orbitect.transfers/1`` document.

    The settings are those of :func:`orbitect.apps.transfers.find_free_transfers`;
    ``member`` is carried in the request for a demo. ``finder`` stands in for the
    search in tests.

    Raises
    ------
    MissionError
        If the request cannot be posed.
    """
    x0 = np.asarray(state, dtype=np.float64)
    check_transfer_request(x0, period_days, family, days, samples)
    request = transfers_request_document(
        state, period_days, family, days=days, samples=samples, member=member, source=source
    )

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        found = finder(
            x0,
            period_days,
            family,
            days=days,
            samples=samples,
            progress=progress,
            time_limit_s=time_limit_s,
        )
        return transfers_document(found, request)

    return Task("transfers", request, run)


TRADE_TIME_FACTOR = 5.0
"""A trade may run this many times the queue's time limit: fifteen minutes by default."""


def trade_task(
    mission: Mission,
    flight_days: Sequence[float] = (60.0, 80.0, 100.0, 120.0, 150.0),
    comparer: Callable[..., RouteTrade] = compare_routes,
    *,
    kinds: Sequence[str] = ROUTE_KINDS,
    shooting_growth: float = SHOOTING_GROWTH,
) -> Task:
    """Return the task that compares every route for a trip to an ``orbitect.trade/1`` document.

    A trade that runs out of time still ends in a document: the kinds of answer
    it did not reach say so in their notes.

    Raises
    ------
    MissionError
        If a limit on flight time or the shooting arcs' growth is out of range.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        trade = comparer(
            mission,
            flight_days=flight_days,
            kinds=kinds,
            progress=progress,
            time_limit_s=time_limit_s,
            shooting_growth=shooting_growth,
        )
        return trade_document(trade)

    request = trade_request_document(
        mission, check_flight_days(flight_days), kinds, check_shooting_growth(shooting_growth)
    )
    return Task("trade", request, run, TRADE_TIME_FACTOR)


EARTH_TIME_FACTOR = 2.0
"""Solving every option of an Earth-orbit trade may run this many times the queue's limit."""


def earth_task(trip: EarthTrip) -> Task:
    """Return the task that solves and checks every option of an Earth-orbit trade.

    The closed forms alone are instant and answered without a job; this solves
    each option as an optimal control problem and checks it, within the time
    limit. Options not reached stay as their closed forms, and the document's
    ``summary.complete`` is false.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        result = earth_trade(trip, solve_options=True, max_seconds=time_limit_s, progress=progress)
        return earth_document(result)

    return Task("earth", asdict(trip), run, EARTH_TIME_FACTOR)


def problem_task(climb: Climb) -> Task:
    """Return the task that answers one climb question as an ``orbitect.problem/1`` document.

    A few seconds: one to three solves, each checked by both reports.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        return problem_document(solve_climb(climb, progress=progress))

    return Task("problem", asdict(climb), run)


DESIGN_TIME_FACTOR = 3.0
"""Designing a transfer between orbits may run this many times the queue's time limit."""


def design_task(pair: OrbitPair) -> Task:
    """Return the task that designs a transfer between two orbits.

    Minutes: a scan of two-burn coasts, each flight time's best refined and
    checked, and the manifolds where they apply. Cut short by the time limit,
    it still ends in a document, with ``complete`` false.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        designed = design_orbit_transfer(pair, max_seconds=time_limit_s, progress=progress)
        return orbit_transfer_document(designed)

    request = asdict(pair)
    request["flight_days"] = list(pair.flight_days)
    return Task("design", request, run, DESIGN_TIME_FACTOR)


SWEEP_TIME_FACTOR = 20.0
"""A departure-date sweep may run this many times the queue's time limit: about an hour
and a half with the default five minutes."""


def sweep_task(mission: Mission) -> Task:
    """Return the task that sweeps a month of departure dates in the real solar system.

    About an hour: six to twenty minutes a date. Cut short by its time limit,
    it still ends in a document, with ``complete`` false.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        swept = sweep_departures(mission, max_seconds=time_limit_s, progress=progress)
        return sweep_document(swept)

    return Task("sweep", mission_document(mission), run, SWEEP_TIME_FACTOR)


def sizing_task(levels_ms: Sequence[float]) -> Task:
    """Return the task that sizes the reference escape's engine: about a minute."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        trade = size_escape_engine(levels_ms, max_seconds=time_limit_s, progress=progress)
        return sizing_document(trade)

    return Task("sizing", {"levels_ms": [float(v) for v in levels_ms]}, run, 2.0)


def disposal_task(orbit: str, keepout_km: float | None, mass_kg: float) -> Task:
    """Return the task that plans every way out from an orbit, each ending judged: minutes."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        plan = plan_disposal(
            orbit,
            keepout_km=keepout_km,
            mass_kg=mass_kg,
            max_seconds=time_limit_s,
            progress=progress,
        )
        return disposal_document(plan)

    request = {"orbit": orbit, "keepout_km": keepout_km, "mass_kg": mass_kg}
    return Task("disposal", request, run, 4.0)


def keeping_task(request: dict[str, Any]) -> Task:
    """Return the task that flies station-keeping on an orbit as a Monte Carlo: minutes.

    ``request`` holds :func:`~orbitect.apps.missions.keep_station`'s keywords and ``orbit``.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        settings = dict(request)
        orbit = settings.pop("orbit")
        flown = keep_station(orbit, **settings, max_seconds=time_limit_s, progress=progress)
        return keeping_document(flown)

    return Task("keeping", dict(request), run, 3.0)


def gateway_task(request: dict[str, Any]) -> Task:
    """Return the task that budgets the Gateway-orbit mission, station-keeping first: minutes."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        return gateway_document(
            gateway_mission(**request, max_seconds=time_limit_s, progress=progress)
        )

    return Task("gateway", dict(request), run, 4.0)


def search_task(mission: Mission, *, longer: bool = False) -> Task:
    """Return the task that solves a mission and searches for a cheaper route: half an hour.

    ``longer`` gives each solve twice the time, for a search whose starts ran
    out of it; the task may then take twice as long.
    """

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        return search_document(
            search_routes(mission, longer=longer, max_seconds=time_limit_s, progress=progress)
        )

    request = {**mission_document(mission), "longer": longer}
    factor = SEARCH_TIME_FACTOR * (2.0 if longer else 1.0)
    return Task("search", request, run, factor)


SEARCH_TIME_FACTOR = 6.0
"""How many of the queue's time limits a route search may take."""


def learned_task(thrust_mms2: float, keepout_km: float, dataset_path: Any) -> Task:
    """Return the task that finds the escape from learned starts: about half a minute."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        progress(Progress("optimize", "Refining each learned start, and checking it"))
        return learned_document(find_from_learned(thrust_mms2, keepout_km, dataset_path))

    request = {"thrust_mms2": thrust_mms2, "keepout_km": keepout_km}
    return Task("learned", request, run, 1.0)


def carry_task(request: dict[str, Any]) -> Task:
    """Return the task that carries an orbit into a model with the Sun or the ephemeris."""

    def run(progress: Callable[[Progress], None], time_limit_s: float) -> dict[str, Any]:
        asked = dict(request)
        asked.pop("name", None)
        state = asked.pop("state_nd")
        period = asked.pop("period_days")
        return carried_document(
            carry_orbit(state, period, **asked, max_seconds=time_limit_s, progress=progress)
        )

    return Task("carry", dict(request), run, 1.0)


_CANCELLED = {"code": "cancelled", "message": "The work was set aside before it finished."}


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
    cancelled: bool = False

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

    def cancel(self, job_id: str) -> Job | None:
        """Set a job aside: one that is waiting never runs, one that is running stops soon.

        A running job stops at its next progress update, so it can take a few
        seconds, or as long as one solve, to give the worker back. A finished
        job is left as it is. Returns the job, or None if there is none with
        that id.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.active:
                job.cancelled = True
                if job.status == QUEUED:
                    job.status, job.error = FAILED, dict(_CANCELLED)
                    job.finished = time.monotonic()
            return job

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
            if self._closed.is_set() or job.cancelled:
                raise _StoppedError
            with self._lock:
                job.progress = update

        with self._lock:
            if job.cancelled:
                return
            job.status, job.started = RUNNING, time.monotonic()
        result: dict[str, Any] | None = None
        error: dict[str, Any] | None = None
        try:
            result = job.task.run(progress, self._time_limit_s * job.task.time_factor)
        except MissionError as failure:
            # Plus what the failure found on the way, such as the least thrust.
            error = {"code": failure.code, "message": failure.message, **error_details(failure)}
        except _StoppedError:
            error = (
                dict(_CANCELLED)
                if job.cancelled
                else {
                    "code": "stopped",
                    "message": "The server shut down before the work finished.",
                }
            )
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
