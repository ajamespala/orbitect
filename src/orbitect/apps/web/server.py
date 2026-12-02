"""The web API: pose a mission or pick a family, run the work in the background, fetch the answer.

Endpoints, all JSON:

``GET /api/health``
    Is the server up, and which version.
``GET /api/options``
    What can be chosen and how to draw the system (``orbitect.options/1``).
``GET /api/orbits/{name}``
    One period of a start orbit (``orbitect.orbit/1``).
``GET /api/families``
    The families of orbits that can be browsed (``orbitect.families/1``).
``POST /api/jobs``
    Queue a piece of work. The body gives its ``kind`` and a ``request``:
    ``"solve"`` with a mission, or ``"family"`` with a family's id. Anything left
    out takes its default. Answers 202 with a job.
``GET /api/jobs/{id}``
    The job: ``queued``, ``running`` with the latest progress, ``done`` with a
    result (``orbitect.solve/1`` or ``orbitect.family/1``), or ``failed`` with a
    reason in plain words.
``POST /api/solves``, ``GET /api/solves/{id}``
    The same queue for solves alone: the body is the mission itself.

Everything else is the viewer's static files. Errors come back as
``{"error": {"code", "message"}}``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from orbitect import __version__
from orbitect.apps.documents import (
    families_document,
    hill_document,
    options_document,
    orbit_document,
)
from orbitect.apps.missions import (
    DEFAULT_FAMILY,
    DEFAULT_MEMBERS,
    Mission,
    MissionError,
    Vehicle,
    browse_family,
    fly,
)
from orbitect.apps.study import (
    DEFAULT_STARTS,
    DEFAULT_TUBE_DAYS,
    HILL_SAMPLES,
    hill_region,
    study_orbit,
)
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.jobs import (
    Browser,
    JobQueue,
    QueueFullError,
    Solver,
    Studier,
    Task,
    family_task,
    solve_task,
    study_task,
)

__all__ = ["STATIC_DIR", "FamilyRequest", "SolveRequest", "create_app"]

_DEFAULT = Mission()


class VehicleRequest(BaseModel):
    """The spacecraft. Every field is optional and defaults to the reference vehicle."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mass_kg: float = Field(default=_DEFAULT.vehicle.mass_kg, description="Mass at the start, kg.")
    thrust_n: float = Field(default=_DEFAULT.vehicle.thrust_n, description="Thrust per axis, N.")
    exhaust_velocity_ms: float = Field(
        default=_DEFAULT.vehicle.exhaust_velocity_ms,
        description="Exhaust velocity, m/s. Converts delta-v to propellant.",
    )


class OptionsRequest(BaseModel):
    """Limits on the trajectory."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    keepout_km: float = Field(
        default=_DEFAULT.keepout_km, description="Radius of the keep-out zone around the Moon, km."
    )
    max_days: float = Field(default=_DEFAULT.max_days, description="Longest allowed flight, days.")
    free_departure: bool = Field(
        default=_DEFAULT.free_departure,
        description="Let the solver choose where on the start orbit to leave from.",
    )


class SolveRequest(BaseModel):
    """A mission to solve."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(default=_DEFAULT.start, description="A start orbit id from /api/options.")
    destination: str = Field(
        default=_DEFAULT.destination, description="A destination id from /api/options."
    )
    vehicle: VehicleRequest = VehicleRequest()
    options: OptionsRequest = OptionsRequest()

    def mission(self) -> Mission:
        """Build the mission, raising :class:`MissionError` if it cannot be posed."""
        return Mission(
            start=self.start,
            destination=self.destination,
            vehicle=Vehicle(**self.vehicle.model_dump()),
            **self.options.model_dump(),
        )


class FamilyRequest(BaseModel):
    """A family of orbits to measure for browsing."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default=DEFAULT_FAMILY, description="A family id from /api/families.")
    source: Literal["catalog", "computed"] = Field(
        default="catalog",
        description="Where the members come from: the shipped catalog samples, or the "
        "model alone, which also finds the family's branch points.",
    )
    branch: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        max_length=4,
        description="For a computed family: the branch points to leave by, in turn, each "
        "counted from 0 along its family.",
    )
    max_members: int | None = Field(
        default=None, description="Most orbits of a computed family. Defaults to 60."
    )


class StudyRequest(BaseModel):
    """One periodic orbit to study: its stability, best push, tubes and Hill region."""

    model_config = ConfigDict(extra="forbid")

    state_nd: list[float] = Field(
        min_length=6,
        max_length=6,
        description="A state on the orbit: position and velocity, nondimensional, rotating "
        "frame, as a family document's member gives it.",
    )
    period_nd: float = Field(gt=0, description="The orbit's period, nondimensional.")
    label: str = Field(default="This orbit", max_length=120, description="What to call it.")
    tube_days: float = Field(
        default=DEFAULT_TUBE_DAYS, description="How long each tube trajectory is flown, in days."
    )
    starts: int = Field(
        default=DEFAULT_STARTS, description="Points around the orbit each tube starts from."
    )
    family: str | None = Field(default=None, description="The family the orbit is from.")
    member: int | None = Field(default=None, ge=0, description="Its place in that family.")


class SolveJob(BaseModel):
    """A solve, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["solve"]
    request: SolveRequest = SolveRequest()


class FamilyJob(BaseModel):
    """A family of orbits, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["family"]
    request: FamilyRequest = FamilyRequest()


class StudyJob(BaseModel):
    """A study of one orbit, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["study"]
    request: StudyRequest


JobRequest = Annotated[SolveJob | FamilyJob | StudyJob, Field(discriminator="kind")]


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(
    *,
    solver: Solver = fly,
    browser: Browser = browse_family,
    studier: Studier = study_orbit,
    time_limit_s: float = 180.0,
    static_dir: Path | None = STATIC_DIR,
) -> FastAPI:
    """Build the web application.

    Parameters
    ----------
    solver : Solver
        What solves a mission. Tests pass a stand-in; the default is the real one.
    browser : Browser
        What measures a family of orbits. Tests pass a stand-in.
    studier : Studier
        What studies one orbit. Tests pass a stand-in.
    time_limit_s : float
        Longest one job may run, in seconds.
    static_dir : Path or None
        Folder with the viewer's files, served at ``/``. None serves the API only.

    Returns
    -------
    fastapi.FastAPI
        The application. Each one owns its own job queue.
    """
    queue = JobQueue(time_limit_s=time_limit_s)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        queue.close()

    app = FastAPI(
        title="Orbitect",
        version=__version__,
        summary="Pose a mission or pick a family of orbits, run the work, fetch the answer.",
        lifespan=lifespan,
    )

    @app.exception_handler(MissionError)
    async def mission_error(_: Request, error: MissionError) -> JSONResponse:
        return _error(422, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'][1:]) or 'body'}: {item['msg']}"
            for item in error.errors()
        )
        return _error(422, "invalid_request", f"The request could not be read. {problems}.")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        return options_document()

    @app.get("/api/orbits/{name}", response_model=None)
    def orbit(name: str) -> dict[str, Any] | JSONResponse:
        try:
            return orbit_document(name)
        except KeyError:
            return _error(404, "unknown_orbit", f"There is no orbit named {name!r}.")

    @app.get("/api/families")
    def families() -> dict[str, Any]:
        return families_document()

    def start(task: Task) -> dict[str, Any] | JSONResponse:
        try:
            job = queue.submit(task)
        except QueueFullError:
            return _error(429, "busy", "Too much work is waiting. Try again in a minute.")
        return queue.document(job)

    def look_up(job_id: str, what: str = "job") -> dict[str, Any] | JSONResponse:
        job = queue.get(job_id)
        if job is None:
            return _error(404, f"unknown_{what}", f"There is no {what} with that id.")
        return queue.document(job)

    @app.post("/api/jobs", status_code=202, response_model=None)
    def start_job(body: JobRequest) -> dict[str, Any] | JSONResponse:
        if isinstance(body, FamilyJob):
            asked = body.request
            return start(
                family_task(
                    asked.id,
                    browser,
                    source=asked.source,
                    branch=asked.branch,
                    max_members=asked.max_members or DEFAULT_MEMBERS,
                )
            )
        if isinstance(body, StudyJob):
            orbit = body.request
            return start(
                study_task(
                    orbit.state_nd,
                    orbit.period_nd,
                    studier,
                    label=orbit.label,
                    tube_days=orbit.tube_days,
                    starts=orbit.starts,
                    family=orbit.family,
                    member=orbit.member,
                )
            )
        return start(solve_task(body.request.mission(), solver))

    @app.get("/api/hill", response_model=None)
    def hill(jacobi_nd: float, samples: int = HILL_SAMPLES) -> dict[str, Any]:
        # About 0.05 s at the default samples: quick enough to answer at once.
        return hill_document(hill_region(jacobi_nd, samples=samples))

    @app.get("/api/jobs/{job_id}", response_model=None)
    def get_job(job_id: str) -> dict[str, Any] | JSONResponse:
        return look_up(job_id)

    @app.post("/api/solves", status_code=202, response_model=None)
    def start_solve(request: SolveRequest) -> dict[str, Any] | JSONResponse:
        return start(solve_task(request.mission(), solver))

    @app.get("/api/solves/{job_id}", response_model=None)
    def get_solve(job_id: str) -> dict[str, Any] | JSONResponse:
        return look_up(job_id, "solve")

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="viewer")
    return app
