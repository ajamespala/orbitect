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
from orbitect.apps.study import OrbitStudy, study_orbit
from orbitect.orbits.catalog import load_orbit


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


@pytest.fixture(scope="session")
def follow_updates() -> list[Progress]:
    """Progress updates from following the halos, filled by ``computed_halos``."""
    return []


@pytest.fixture(scope="session")
def computed_halos(follow_updates: list[Progress]) -> FamilyRibbon:
    """The southern L2 halos followed from the model, with their branch points."""
    return browse_family("halo-l2-s", source="computed", points=61, progress=follow_updates.append)


@pytest.fixture(scope="session")
def butterflies(computed_halos: FamilyRibbon) -> FamilyRibbon:
    """The family that leaves the halos at their last period doubling."""
    return browse_family("halo-l2-s", source="computed", branch=[2], points=61)


@pytest.fixture(scope="session")
def study_updates() -> list[Progress]:
    """Progress updates from studying the session's halo, filled by ``halo_study``."""
    return []


@pytest.fixture(scope="session")
def halo_study(study_updates: list[Progress]) -> OrbitStudy:
    """The southern L2 halo from the catalog, studied with short, sparse tubes."""
    orbit = load_orbit("halo_l2_southern")
    return study_orbit(
        orbit.x0, orbit.period, tube_days=40.0, starts=6, progress=study_updates.append
    )
