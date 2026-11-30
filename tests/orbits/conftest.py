"""Fixtures shared by the orbit tests."""

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.bifurcation import Bifurcation, branch_family, find_bifurcations
from orbitect.orbits.family import Family, continue_family
from orbitect.orbits.jpl import sample_family
from orbitect.orbits.shooting import SymmetricShooting

from orbits_support import hits_the_moon, on_plane


@pytest.fixture(scope="session")
def halos() -> Family:
    """The southern L2 halo family, from one orbit near L2 to the lunar surface.

    The start is the catalog member at the planar end of the family, where
    the halos leave the Lyapunov orbits: 15.14 days, starting 40 km below the
    Moon's orbital plane. Every other member is found by continuation.
    """
    catalog = sample_family("halo", libration_point=2, branch="S")
    start = int(np.argmax(catalog.x0[:, 0]))
    return continue_family(
        SymmetricShooting(CR3BP(EARTH_MOON.mu)),
        on_plane(catalog.x0[start]),
        catalog.period[start],
        name="halo",
        toward=("x", -1),
        step=0.02,
        stop=hits_the_moon,
    )


@pytest.fixture(scope="session")
def halo_bifurcations(halos: Family) -> list[Bifurcation]:
    """The fold and the two period doublings of the southern L2 halo family."""
    return find_bifurcations(halos)


@pytest.fixture(scope="session")
def butterflies(halos: Family, halo_bifurcations: list[Bifurcation]) -> Family:
    """The family that leaves the halos at their second period doubling.

    Stepped off toward smaller x, which is the crossing JPL lists butterflies
    at, and continued to a period of 17 days.
    """
    day = EARTH_MOON.TU_s / 86400.0
    return branch_family(
        halos,
        halo_bifurcations[-1],
        offset=-1e-3,
        name="butterfly",
        step=0.01,
        stop=lambda x0, period: bool(period * day > 17.0),
    )
