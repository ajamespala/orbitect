"""Shared fixtures: one real reference solve and one real family for the apps tests."""

import pytest

from orbitect.apps.missions import (
    FamilyRibbon,
    Mission,
    MissionResult,
    Progress,
    browse_family,
    fly,
)


@pytest.fixture(scope="session")
def updates() -> list[Progress]:
    """Progress updates from the default mission's solve, filled by ``result``."""
    return []


@pytest.fixture(scope="session")
def result(updates: list[Progress]) -> MissionResult:
    """The default mission, the reference escape, solved once."""
    return fly(Mission(), progress=updates.append)


@pytest.fixture(scope="session")
def family_updates() -> list[Progress]:
    """Progress updates from measuring the session's family, filled by ``ribbon``."""
    return []


@pytest.fixture(scope="session")
def ribbon(family_updates: list[Progress]) -> FamilyRibbon:
    """The distant retrograde orbits, measured once: some inside the default
    keep-out zone and some outside, most stable and a few not quite."""
    return browse_family("dro", progress=family_updates.append)
