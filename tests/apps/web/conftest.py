"""Fixtures for the web tests."""

import pytest

from orbitect.apps.missions import MissionResult

from stub_solver import StubSolver


@pytest.fixture
def stub(result: MissionResult) -> StubSolver:
    """A solver that answers at once with the session's real reference result."""
    return StubSolver(result)
