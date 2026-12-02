"""Fixtures for the web tests."""

from collections.abc import Callable

import pytest

from orbitect.apps.missions import FamilyRibbon, MissionResult, Tubes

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
