"""Phase 1 gate: every shipped orbit reproduces JPL's catalog values.

The seven validation orbits are the gate; orbits added later get the same checks.
"""

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.verify import propagation as vp

CR = CR3BP(EARTH_MOON.mu)
ORBITS = {name: load_orbit(name) for name in list_orbits()}
NAMES = sorted(ORBITS)


@pytest.mark.parametrize("name", NAMES)
def test_jacobi_constant_matches_catalog(name: str) -> None:
    # JPL publishes 15 significant digits of a value near 3; measured worst case 3.1e-15.
    orbit = ORBITS[name]
    assert abs(float(CR.jacobi_constant(orbit.x0)) - orbit.jacobi) < 1e-14


@pytest.mark.parametrize("name", NAMES)
def test_stability_index_matches_catalog(name: str) -> None:
    # Measured worst case 6e-10 relative (the Lyapunov orbit, index 53.67).
    orbit = ORBITS[name]
    index = vp.stability_index(vp.monodromy(CR, orbit.x0, orbit.period))
    np.testing.assert_allclose(index, orbit.stability, rtol=1e-7)


@pytest.mark.parametrize("name", NAMES)
def test_orbit_closes_after_one_period(name: str) -> None:
    # Measured worst case 2.0e-11 (Lyapunov, the most unstable).
    orbit = ORBITS[name]
    assert vp.periodicity_error(CR, orbit.x0, orbit.period) < 1e-9


@pytest.mark.parametrize("name", NAMES)
def test_reversibility(name: str) -> None:
    # Measured worst case 1.6e-11 (3:1 resonant). The thesis's tuned MATLAB ode89
    # reports between 1.1e-12 and 1.5e-6 across these orbits.
    orbit = ORBITS[name]
    assert vp.reversibility_error(CR, orbit.x0, orbit.period) < 1e-10


@pytest.mark.parametrize("name", NAMES)
def test_jacobi_drift_over_one_period(name: str) -> None:
    # Measured worst case 3.1e-13 (3:1 resonant).
    orbit = ORBITS[name]
    assert vp.invariant_drift(CR, CR.jacobi_constant, orbit.x0, orbit.period) < 1e-11


@pytest.mark.slow
@pytest.mark.parametrize("name", ["butterfly_northern", "resonant_3_1"])
def test_step_cap_improves_reversibility_on_close_approach_orbits(name: str) -> None:
    # Thesis section 2.5: capping the step at 0.001 improves reversibility on orbits
    # with fast close approaches. At these tolerances the uncapped error is already
    # within a few hundred rounding errors, so the size of the gain depends on the
    # machine: measured between 3.5x and 80x across Linux and macOS runners. The
    # test asserts the direction and a bound, not the factor.
    orbit = ORBITS[name]
    free = vp.reversibility_error(CR, orbit.x0, orbit.period)
    capped = vp.reversibility_error(CR, orbit.x0, orbit.period, max_step=0.001)
    assert capped < free / 2
    assert capped < 1e-11


def test_stability_index_of_known_matrices() -> None:
    assert vp.stability_index(np.eye(6)) == 1.0
    np.testing.assert_allclose(vp.stability_index(np.diag([4.0, 0.25])), 2.125, rtol=1e-15)
