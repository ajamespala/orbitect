"""Fixtures for the web tests."""

import pytest

from orbitect.apps.missions import FamilyRibbon, MissionResult

from stub_solver import StubBrowser, StubSolver


@pytest.fixture
def stub(result: MissionResult) -> StubSolver:
    """A solver that answers at once with the session's real reference result."""
    return StubSolver(result)


@pytest.fixture
def stub_browser(ribbon: FamilyRibbon) -> StubBrowser:
    """A browser that answers at once with the session's real family."""
    return StubBrowser(ribbon)
