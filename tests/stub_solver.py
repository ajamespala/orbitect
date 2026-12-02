"""Stand-ins for the solver and the family browser, for testing the queue and the API."""

import threading
from collections.abc import Callable, Sequence

from orbitect.apps.missions import (
    FamilyRibbon,
    Mission,
    MissionError,
    MissionResult,
    NoTrajectoryError,
    Progress,
    TimeLimitError,
)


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


class StubBrowser:
    """Returns a prepared family at once, whichever one is asked for.

    The family ``"short-l5"`` runs out of time, so tests can reach that path.
    """

    def __init__(self, ribbon: FamilyRibbon) -> None:
        self.ribbon = ribbon
        self.calls: list[str] = []
        self.asked: list[dict] = []

    def __call__(
        self,
        family_id: str,
        *,
        source: str = "catalog",
        branch: Sequence[int] = (),
        max_members: int = 60,
        progress: Callable[[Progress], None] | None = None,
        time_limit_s: float | None = None,
    ) -> FamilyRibbon:
        self.calls.append(family_id)
        self.asked.append({"source": source, "branch": list(branch), "max_members": max_members})
        if progress is not None:
            progress(Progress("measure", "Measuring orbit 3 of 8", fraction=0.25))
        if family_id == "short-l5":
            raise TimeLimitError(time_limit_s or 0.0)
        return self.ribbon


def finds_no_family(family_id: str, **_: object) -> FamilyRibbon:
    """A browser that fails on every family. Importable by name, so it can run in
    another process."""
    raise MissionError("no_family", f"The family {family_id} could not be measured.")
