"""The web API: pose a mission, run the solve in the background, fetch the answer.

Endpoints, all JSON:

``GET /api/health``
    Is the server up, and which version.
``GET /api/options``
    What can be chosen and how to draw the system (``orbitect.options/1``).
``GET /api/orbits/{name}``
    One period of a start orbit (``orbitect.orbit/1``).
``POST /api/solves``
    Queue a solve. The body names a start, a destination and, optionally, the
    vehicle and limits; anything left out takes its default. Answers 202 with a
    job.
``GET /api/solves/{id}``
    The job: ``queued``, ``running`` with the latest progress, ``done`` with an
    ``orbitect.solve/1`` result, or ``failed`` with a reason in plain words.

Everything else is the viewer's static files. Errors come back as
``{"error": {"code", "message"}}``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from orbitect import __version__
from orbitect.apps.documents import options_document, orbit_document
from orbitect.apps.missions import Mission, MissionError, Vehicle, fly
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.jobs import JobQueue, QueueFullError, Solver

__all__ = ["STATIC_DIR", "SolveRequest", "create_app"]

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


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(
    *, solver: Solver = fly, time_limit_s: float = 180.0, static_dir: Path | None = STATIC_DIR
) -> FastAPI:
    """Build the web application.

    Parameters
    ----------
    solver : Solver
        What solves a mission. Tests pass a stand-in; the default is the real one.
    time_limit_s : float
        Longest a solve may run, in seconds.
    static_dir : Path or None
        Folder with the viewer's files, served at ``/``. None serves the API only.

    Returns
    -------
    fastapi.FastAPI
        The application. Each one owns its own job queue.
    """
    queue = JobQueue(solver, time_limit_s=time_limit_s)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        queue.close()

    app = FastAPI(
        title="Orbitect",
        version=__version__,
        summary="Pose a mission, run the solve, fetch a checked trajectory.",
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

    @app.post("/api/solves", status_code=202, response_model=None)
    def start_solve(request: SolveRequest) -> dict[str, Any] | JSONResponse:
        mission = request.mission()
        try:
            job = queue.submit(mission)
        except QueueFullError:
            return _error(429, "busy", "Too many solves are waiting. Try again in a minute.")
        return queue.document(job)

    @app.get("/api/solves/{job_id}", response_model=None)
    def get_solve(job_id: str) -> dict[str, Any] | JSONResponse:
        job = queue.get(job_id)
        if job is None:
            return _error(404, "unknown_solve", "There is no solve with that id.")
        return queue.document(job)

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="viewer")
    return app
