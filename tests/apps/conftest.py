"""Shared fixtures: one real reference solve and one real family for the apps tests."""

import pytest
from lyapunov import lyapunov

from orbitect.apps.missions import (
    FamilyRibbon,
    Mission,
    MissionResult,
    Progress,
    Tubes,
    browse_family,
    fly,
    fly_tubes,
)
from orbitect.apps.transfers import FreeTransfers, find_free_transfers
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
def tube_updates() -> list[Progress]:
    """Progress updates from flying the session's tubes, filled by ``tubes``."""
    return []


@pytest.fixture(scope="session")
def tubes(tube_updates: list[Progress]) -> Tubes:
    """The trajectories that leave the reference halo, from eight points round it."""
    halo = load_orbit("halo_l2_southern")
    return fly_tubes(
        halo.x0, halo.period_days, starts=8, name="L2 halo orbit", progress=tube_updates.append
    )


@pytest.fixture(scope="session")
def l1_transfers() -> FreeTransfers:
    """The free transfers from the L1 Lyapunov orbit at C = 3.15 to its L2 partner."""
    orbit = lyapunov(1, 3.15)
    return find_free_transfers(orbit.x0, orbit.period_days, "lyapunov-l1", samples=40)


# --- What runs only in the full suite --------------------------------------------
#
# CI runs everything once and `pytest -m "not slow"` elsewhere. A test is slow if
# it, or a fixture it needs, takes more than about 30 s; marking every user of a
# slow fixture keeps that fixture from being built at all in the quick runs.

SLOW_FIXTURES = frozenset({"computed_halos", "butterflies", "direct"})
"""Fixtures that take more than about 30 s to build."""

SLOW_TESTS = frozenset(
    {
        "test_multiple_shooting_optimizes_the_scanned_burn_to_a_local_optimum",
        "test_the_instant_burn_is_the_floor_for_leaving_at_once",
        "test_free_departure_leaves_early_and_saves_delta_v",
        "test_instant_burns_are_the_floor_for_leaving_at_once",
    }
)
"""Tests that take more than about 30 s on their own."""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        needs = set(getattr(item, "fixturenames", ()))
        if needs & SLOW_FIXTURES or item.name in SLOW_TESTS:
            item.add_marker(pytest.mark.slow)
