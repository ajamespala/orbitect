"""Fixtures for the web tests."""

from collections.abc import Callable

import pytest

from orbitect.apps.missions import (
    FamilyRibbon,
    Mission,
    MissionResult,
    RoutePoint,
    RouteSeries,
    RouteTrade,
    Tubes,
)

from stub_solver import StubBrowser, StubSolver


@pytest.fixture
def stub(result: MissionResult) -> StubSolver:
    """A solver that answers at once with the session's real reference result."""
    return StubSolver(result)


@pytest.fixture
def stub_browser(ribbon: FamilyRibbon) -> StubBrowser:
    """A browser that answers at once with the session's real family."""
    return StubBrowser(ribbon)


@pytest.fixture
def flier(tubes: Tubes) -> Callable[..., Tubes]:
    """Flies any orbit's tubes at once: the session's real ones, with what was asked."""
    asked: list[dict] = []

    def fly_at_once(state: list[float], period_days: float, **settings: object) -> Tubes:
        asked.append({"state": list(state), "period_days": period_days, **settings})
        return tubes

    fly_at_once.asked = asked  # type: ignore[attr-defined]
    return fly_at_once


@pytest.fixture
def comparer() -> Callable[..., RouteTrade]:
    """Compares any trip's routes at once, with one made-up answer, and records what was asked."""
    asked: list[dict] = []

    def compare_at_once(mission: Mission, **settings: object) -> RouteTrade:
        asked.append({"mission": mission, **settings})
        point = RoutePoint(42.5, 264.6, 84.4, True, "It can be flown", "Thrusting, then coasting")
        series = RouteSeries("direct", True, "Direct, thrusting", "Leave at once.", (point,))
        return RouteTrade(mission, (60.0, 150.0), (series,))

    compare_at_once.asked = asked  # type: ignore[attr-defined]
    return compare_at_once
