"""Shooting equations for periodic orbits and the Newton corrector that solves them."""

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.orbits.correct import correct_symmetric
from orbitect.orbits.jpl import sample_family
from orbitect.orbits.shooting import (
    PeriodicShooting,
    ShootingEquations,
    ShootingError,
    SymmetricShooting,
    correct,
)
from orbitect.propagate import PropagationError
from orbitect.verify import propagation as vp

CR = CR3BP(EARTH_MOON.mu)

# Every shipped orbit except the L4 long-period orbit, which does not cross the
# x-z plane at a right angle.
SYMMETRIC = [name for name in list_orbits() if name != "long_period_l4"]


def round7(value: float) -> float:
    """Round to 7 significant digits, as a printed table would."""
    return float(f"{value:.6e}")


def seven_digit_seed(name: str) -> tuple[np.ndarray, float]:
    """A catalog state on the x-z plane, rounded to 7 digits except for x."""
    orbit = load_orbit(name)
    z = orbit.x0[2] if abs(orbit.x0[2]) > 1e-12 else 0.0
    seed = np.array([orbit.x0[0], 0.0, round7(z), 0.0, round7(orbit.x0[4]), 0.0])
    return seed, round7(orbit.period)


class Circle:
    """One equation in two unknowns, x^2 + y^2 = 1: its solutions are a circle."""

    names = ("x", "period")

    def evaluate(self, unknowns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = unknowns
        return np.array([x * x + y * y - 1.0]), np.array([[2.0 * x, 2.0 * y]])

    def orbit(self, unknowns: np.ndarray) -> tuple[np.ndarray, float]:
        return unknowns[:1], float(unknowns[1])

    def unknowns(self, x0: np.ndarray, period: float) -> np.ndarray:
        return np.array([x0[0], period])


class Unflyable(Circle):
    """Equations whose trial orbits fail in the propagator."""

    def evaluate(self, unknowns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise PropagationError("integration failed at t = 0.1: step size too small")


def finite_difference(equations: ShootingEquations, point: np.ndarray, step: float) -> np.ndarray:
    columns = []
    for k in range(point.size):
        shift = np.zeros(point.size)
        shift[k] = step
        ahead, _ = equations.evaluate(point + shift)
        behind, _ = equations.evaluate(point - shift)
        columns.append((ahead - behind) / (2.0 * step))
    return np.array(columns).T


# --- The corrector on a problem with a known answer --------------------------------


def test_corrector_finds_the_nearest_solution_when_nothing_is_pinned() -> None:
    # Each step is the smallest that satisfies the linearized equation, which for
    # a circle is straight toward the center. So the result is the point of the
    # circle on the ray through the start.
    start = np.array([1.6, 1.2])
    result = correct(Circle(), start)
    np.testing.assert_allclose(result.unknowns, start / 2.0, rtol=1e-12)
    assert result.residual < 1e-11
    assert 0 < result.iterations <= 6
    assert result.jacobian.shape == (1, 2)


def test_corrector_holds_what_is_pinned() -> None:
    result = correct(Circle(), [0.6, 0.7], fix="x")
    np.testing.assert_allclose(result.unknowns, [0.6, 0.8], rtol=1e-12)
    # A linear condition: stay on the line x + y = 1.4, which meets the circle at
    # (0.6, 0.8) and (0.8, 0.6).
    lined = correct(Circle(), [0.55, 0.85], rows=[[1.0, 1.0]], targets=[1.4])
    np.testing.assert_allclose(lined.unknowns, [0.6, 0.8], rtol=1e-11)
    already = correct(Circle(), [0.6, 0.8])
    assert already.iterations == 0


def test_corrector_rejects_bad_input_and_reports_failure() -> None:
    with pytest.raises(ValueError, match="shape"):
        correct(Circle(), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="cannot fix"):
        correct(Circle(), [0.6, 0.7], fix="vy")
    with pytest.raises(ValueError, match="rows and targets"):
        correct(Circle(), [0.6, 0.7], rows=[[1.0, 1.0]], targets=[1.0, 2.0])
    # Pinned at x = 2 there is no point of the unit circle.
    with pytest.raises(ShootingError, match="no convergence"):
        correct(Circle(), [2.0, 0.1], fix="x")
    # A trial orbit the propagator cannot fly is reported as a failed correction.
    with pytest.raises(ShootingError, match="could not be flown"):
        correct(Unflyable(), [0.6, 0.7])


# --- Symmetric orbits --------------------------------------------------------------


@pytest.mark.parametrize("name", SYMMETRIC)
@pytest.mark.parametrize("fix", ["x", "period"])
def test_one_arc_reproduces_the_phase_1_corrector(name: str, fix: str) -> None:
    seed, period = seven_digit_seed(name)
    planar = seed[2] == 0.0
    equations = SymmetricShooting(CR, planar=planar)
    result = correct(equations, equations.unknowns(seed, period), fix=fix)
    reference = correct_symmetric(CR, seed, period, fix=fix)  # type: ignore[arg-type]
    # The same Newton iteration on the same equations: equal to rounding.
    np.testing.assert_allclose(result.x0, reference.x0, rtol=0.0, atol=1e-13)
    assert result.period == pytest.approx(reference.period, abs=1e-13)
    assert result.iterations == reference.iterations


@pytest.mark.parametrize("name", SYMMETRIC)
def test_several_arcs_give_the_same_orbit_as_one(name: str) -> None:
    seed, period = seven_digit_seed(name)
    planar = seed[2] == 0.0
    one = SymmetricShooting(CR, planar=planar)
    three = SymmetricShooting(CR, planar=planar, arcs=3)
    single = correct(one, one.unknowns(seed, period), fix="x")
    split = correct(three, three.unknowns(seed, period), fix="x")
    # Measured worst case 2e-12 in the period (the 3:1 resonant orbit).
    np.testing.assert_allclose(split.x0, single.x0, rtol=0.0, atol=1e-11)
    assert split.period == pytest.approx(single.period, abs=1e-10)
    assert split.unknowns.size == single.unknowns.size + 2 * (4 if planar else 6)
    assert vp.periodicity_error(CR, split.x0, split.period) < 1e-9


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("halo_l2_southern", {}),
        ("halo_l2_southern", {"arcs": 3}),
        ("lyapunov_l1", {"planar": True}),
        ("lyapunov_l1", {"planar": True, "arcs": 2}),
        ("distant_retrograde", {}),
    ],
)
def test_symmetric_jacobian_matches_finite_differences(name: str, options: dict) -> None:
    seed, period = seven_digit_seed(name)
    equations = SymmetricShooting(CR, **options)
    point = equations.unknowns(seed, period)
    _, jacobian = equations.evaluate(point)
    numeric = finite_difference(equations, point, 1e-7)
    # Central differences. The L1 Lyapunov orbit sets the step: its entries reach
    # 2,100 and its third derivatives are large, so a step of 1e-6 leaves a
    # truncation error of 1e-6 of the largest entry. At 1e-7 the measured worst
    # case is 2e-8.
    assert np.abs(jacobian - numeric).max() < 1e-6 * np.abs(jacobian).max()
    assert jacobian.shape == (point.size - 1, point.size)


def test_names_follow_the_unknowns() -> None:
    assert SymmetricShooting(CR).names == ("x", "z", "vy", "period")
    assert SymmetricShooting(CR, planar=True).names == ("x", "vy", "period")
    assert SymmetricShooting(CR, symmetry="x_axis").names == ("x", "vy", "vz", "period")
    split = SymmetricShooting(CR, arcs=2).names
    assert split == ("x", "z", "vy", "x_1", "y_1", "z_1", "vx_1", "vy_1", "vz_1", "period")
    assert PeriodicShooting(CR, arcs=1).names == ("x", "y", "z", "vx", "vy", "vz", "period")
    assert len(PeriodicShooting(CR, arcs=3).names) == 19


def test_axial_orbit_through_its_x_axis_symmetry() -> None:
    # Axial orbits cross the x-axis at a right angle, not the x-z plane. JPL lists
    # them at such a crossing.
    family = sample_family("axial", libration_point=1)
    orbit = family[3]
    seed = np.array([orbit.x0[0], 0.0, 0.0, 0.0, round7(orbit.x0[4]), round7(orbit.x0[5])])
    equations = SymmetricShooting(CR, symmetry="x_axis")
    result = correct(equations, equations.unknowns(seed, round7(orbit.period)), fix="x")
    assert result.iterations <= 3
    np.testing.assert_allclose(result.x0, orbit.x0, rtol=0.0, atol=1e-9)
    assert result.period == pytest.approx(orbit.period, abs=1e-8)
    assert float(CR.jacobi_constant(result.x0)) == pytest.approx(orbit.jacobi, abs=1e-9)
    assert vp.periodicity_error(CR, result.x0, result.period) < 1e-10
    numeric = finite_difference(equations, result.unknowns, 1e-6)
    assert np.abs(result.jacobian - numeric).max() < 1e-6 * np.abs(result.jacobian).max()


def test_symmetric_shooting_rejects_what_it_cannot_represent() -> None:
    equations = SymmetricShooting(CR)
    with pytest.raises(ValueError, match="y, vx, vz equal to zero"):
        equations.unknowns([1.0, 0.1, 0.0, 0.0, 0.2, 0.0], 3.0)
    with pytest.raises(ValueError, match="shape"):
        equations.unknowns([1.0, 0.0, 0.0], 3.0)
    with pytest.raises(ValueError, match="y, z, vx, vz equal to zero"):
        SymmetricShooting(CR, planar=True).unknowns([1.0, 0.0, 0.1, 0.0, 0.2, 0.0], 3.0)
    with pytest.raises(ValueError, match="unknown symmetry"):
        SymmetricShooting(CR, symmetry="diagonal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="arcs"):
        SymmetricShooting(CR, arcs=0)
    with pytest.raises(ValueError, match="x-z plane"):
        SymmetricShooting(CR, symmetry="x_axis", planar=True)
    with pytest.raises(ValueError, match="arcs"):
        PeriodicShooting(CR, arcs=0)
    with pytest.raises(ValueError, match="shape"):
        PeriodicShooting(CR).unknowns([1.0, 0.0, 0.0], 3.0)


# --- Any periodic orbit ------------------------------------------------------------


@pytest.mark.parametrize("arcs", [1, 4])
def test_general_equations_recover_an_orbit_with_no_symmetry_used(arcs: int) -> None:
    # The L4 long-period orbit never crosses the x-z plane at a right angle. From
    # a 7-digit seed, with the period held, it converges in one or two steps to
    # within the rounding of the seed (5e-8) of the catalog state.
    orbit = load_orbit("long_period_l4")
    seed = np.array([round7(v) for v in orbit.x0])
    equations = PeriodicShooting(CR, arcs=arcs)
    result = correct(equations, equations.unknowns(seed, orbit.period), fix="period")
    assert result.iterations <= 3
    assert result.period == orbit.period
    np.testing.assert_allclose(result.x0, orbit.x0, rtol=0.0, atol=2e-7)
    assert vp.periodicity_error(CR, result.x0, result.period) < 1e-10


def test_general_equations_leave_exactly_one_direction_free() -> None:
    # At an orbit the Jacobian, with its row that forbids sliding along the orbit,
    # sends exactly one direction to zero: the step to the next family member.
    # The closure equations alone repeat each other once, because an arc cannot
    # end with the wrong Jacobi constant.
    halo = load_orbit("halo_l2_southern")
    equations = PeriodicShooting(CR, arcs=4)
    result = correct(equations, equations.unknowns(halo.x0, halo.period))
    singular = np.linalg.svd(result.jacobian, compute_uv=False)
    assert singular[-1] < 1e-10
    assert singular[-2] > 1e-4
    closure = np.linalg.svd(result.jacobian[:-1], compute_uv=False)
    assert closure[-1] < 1e-10
    # The slide along the orbit is not that direction: the last row removes it.
    slide = result.jacobian[-1]
    assert np.abs(result.jacobian[:-1] @ slide).max() < 1e-8
    assert np.linalg.norm(slide) == pytest.approx(1.0)


@pytest.mark.parametrize("arcs", [1, 3])
def test_general_jacobian_matches_finite_differences(arcs: int) -> None:
    halo = load_orbit("halo_l2_southern")
    equations = PeriodicShooting(CR, arcs=arcs)
    point = equations.unknowns(halo.x0, halo.period)
    _, jacobian = equations.evaluate(point)
    numeric = finite_difference(equations, point, 1e-6)
    # The last row is not a derivative; the rest are. Measured 3e-9 relative.
    closure = jacobian[:-1]
    assert np.abs(closure - numeric[:-1]).max() < 1e-6 * np.abs(closure).max()


def test_general_equations_agree_with_the_symmetric_ones() -> None:
    # Hold the period and both formulations must find the same orbit: the family
    # has one member with that period near the seed.
    seed, _ = seven_digit_seed("nrho_9_2_l2_southern")
    target = load_orbit("nrho_9_2_l2_southern").period
    mirror = SymmetricShooting(CR)
    general = PeriodicShooting(CR, arcs=3)
    by_symmetry = correct(mirror, mirror.unknowns(seed, target), fix="period")
    by_closure = correct(general, general.unknowns(seed, target), fix="period")
    # The general result may sit at a slightly different point of the same orbit,
    # so compare what does not depend on the point. Measured 3e-13.
    assert float(CR.jacobi_constant(by_closure.x0)) == pytest.approx(
        float(CR.jacobi_constant(by_symmetry.x0)), abs=1e-10
    )
    assert vp.periodicity_error(CR, by_closure.x0, by_closure.period) < 1e-9
