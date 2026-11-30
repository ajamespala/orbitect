"""Shared fixtures: one real reference solve for every test of the apps layer."""

import pytest

from orbitect.apps.missions import Mission, MissionResult, Progress, fly


@pytest.fixture(scope="session")
def updates() -> list[Progress]:
    """Progress updates from the default mission's solve, filled by ``result``."""
    return []


@pytest.fixture(scope="session")
def result(updates: list[Progress]) -> MissionResult:
    """The default mission, the reference escape, solved once."""
    return fly(Mission(), progress=updates.append)
