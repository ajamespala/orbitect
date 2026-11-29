"""A stand-in solver for testing the queue and the API without real solves."""

import threading
from collections.abc import Callable

from orbitect.apps.missions import Mission, MissionResult, NoTrajectoryError, Progress


class StubSolver:
    """Returns a prepared result, optionally waiting for a signal first.

    A mission with ``max_days`` of 13 fails as "no trajectory" and one with 17
    raises an unexpected error, so tests can reach both failure paths.
    """

    def __init__(self, result: MissionResult) -> None:
        self.result = result
        self.calls: list[Mission] = []
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.time_limits: list[float | None] = []

    def __call__(
        self,
        mission: Mission,
        *,
        progress: Callable[[Progress], None] | None = None,
        time_limit_s: float | None = None,
    ) -> MissionResult:
        self.calls.append(mission)
        self.time_limits.append(time_limit_s)
        if progress is not None:
            progress(Progress("optimize", "Optimizing the departure: 265.2 m/s", 265.2, 61))
        self.started.set()
        assert self.gate.wait(timeout=30.0), "test never released the solver"
        if progress is not None:
            progress(Progress("verify", "Flying it through the propagator to check"))
        if mission.max_days == 13.0:
            raise NoTrajectoryError("stub")
        if mission.max_days == 17.0:
            raise ZeroDivisionError("stub bug")
        return MissionResult(
            mission, self.result.solution, self.result.report, self.result.optimality
        )


def finds_nothing(mission: Mission, **_: object) -> MissionResult:
    """A solver that never finds a trajectory. Importable by name, so it can run in
    another process."""
    raise NoTrajectoryError("stub")
