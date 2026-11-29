"""Phase 1 gate: the corrector recovers each symmetric orbit from 7-digit seeds."""

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.orbits.correct import CorrectorError, correct_symmetric
from orbitect.verify import propagation as vp

CR = CR3BP(EARTH_MOON.mu)

# Every shipped orbit except the L4 long-period orbit, which does not cross the
# x-z plane perpendicularly.
SYMMETRIC = [name for name in list_orbits() if name != "long_period_l4"]


def round7(value: float) -> float:
    """Round to 7 significant digits, as a printed table would."""
    return float(f"{value:.6e}")


def on_plane(x0: np.ndarray) -> np.ndarray:
    """Catalog state with its rounding-level off-plane components set to zero."""
    z = x0[2] if abs(x0[2]) > 1e-12 else 0.0
    return np.array([x0[0], 0.0, z, 0.0, x0[4], 0.0])


@pytest.mark.parametrize("name", SYMMETRIC)
def test_recovers_catalog_orbit_from_seven_digit_seed(name: str) -> None:
    # Keep x at the catalog value so the answer is the catalog orbit itself; round
    # everything else to 7 digits. Measured: 1 or 2 iterations, state within 6e-12
    # and period within 7e-11 of JPL.
    orbit = load_orbit(name)
    truth = on_plane(orbit.x0)
    seed = np.array([round7(v) for v in truth])
    seed[0] = truth[0]

    result = correct_symmetric(CR, seed, round7(orbit.period), fix="x")
    assert result.iterations <= 3
    assert result.residual < 1e-11
    np.testing.assert_allclose(result.x0, truth, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.period, orbit.period, rtol=0, atol=1e-9)
    # A corrected half orbit closes over the full period (measured worst 2e-11).
    assert vp.periodicity_error(CR, result.x0, result.period) < 1e-9


@pytest.mark.parametrize("name", SYMMETRIC)
def test_recovers_catalog_orbit_with_period_fixed(name: str) -> None:
    # Hold the period at the catalog value and round the whole state. Measured: 1
    # or 2 iterations, state within 2e-10 of JPL.
    orbit = load_orbit(name)
    truth = on_plane(orbit.x0)
    seed = np.array([round7(v) for v in truth])

    result = correct_symmetric(CR, seed, orbit.period, fix="period")
    assert result.iterations <= 3
    assert result.period == orbit.period
    np.testing.assert_allclose(result.x0, truth, rtol=0, atol=1e-8)


@pytest.mark.parametrize("fix", ["z", "vy"])
def test_other_fixed_quantities_stay_fixed(fix: str) -> None:
    orbit = load_orbit("halo_l2_southern")
    seed = np.array([round7(v) for v in on_plane(orbit.x0)])
    result = correct_symmetric(CR, seed, round7(orbit.period), fix=fix)  # type: ignore[arg-type]
    index = {"z": 2, "vy": 4}[fix]
    assert result.x0[index] == seed[index]
    assert result.residual < 1e-11
    # A neighbouring member of the same family: close to, but not, the catalog orbit.
    assert 0 < np.abs(result.x0 - orbit.x0).max() < 1e-5


def test_converged_seed_needs_no_iterations_and_planar_stays_planar() -> None:
    orbit = load_orbit("distant_retrograde")
    result = correct_symmetric(CR, on_plane(orbit.x0), orbit.period, tol=1e-10)
    assert result.iterations == 0
    np.testing.assert_array_equal(result.x0, on_plane(orbit.x0))

    seed = np.array([round7(v) for v in on_plane(orbit.x0)])
    moved = correct_symmetric(CR, seed, round7(orbit.period))
    assert moved.x0[2] == 0.0
    assert moved.x0[5] == 0.0


def test_refines_gateway_orbit_to_the_exact_resonant_period() -> None:
    # The catalog member is 0.03 percent off the 9:2 period; fixing the period
    # finds the family member that has it exactly.
    orbit = load_orbit("nrho_9_2_l2_southern")
    target = float(units.days_to_nd(29.530588 * 2 / 9))
    result = correct_symmetric(CR, on_plane(orbit.x0), target, fix="period")
    assert result.period == target
    assert result.iterations <= 5
    assert vp.periodicity_error(CR, result.x0, result.period) < 1e-9
    # It moved along the family, a little.
    assert 1e-6 < np.abs(result.x0 - orbit.x0).max() < 1e-2


def test_bad_seeds_are_rejected() -> None:
    orbit = load_orbit("halo_l2_southern")
    off_plane = on_plane(orbit.x0)
    off_plane[1] = 1e-3
    with pytest.raises(ValueError, match="x-z plane"):
        correct_symmetric(CR, off_plane, orbit.period)
    with pytest.raises(ValueError, match="shape"):
        correct_symmetric(CR, np.zeros(5), orbit.period)
    planar = on_plane(load_orbit("distant_retrograde").x0)
    with pytest.raises(ValueError, match="planar"):
        correct_symmetric(CR, planar, 3.0, fix="z")


def test_failure_to_converge_raises() -> None:
    orbit = load_orbit("halo_l2_southern")
    seed = np.array([round7(v) for v in on_plane(orbit.x0)])
    with pytest.raises(CorrectorError, match="no convergence"):
        correct_symmetric(CR, seed, round7(orbit.period), max_iterations=0, tol=1e-13)
