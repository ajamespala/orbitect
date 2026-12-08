"""The Moon's gravity field in the CR3BP's rotating frame, light enough for the solver."""

import casadi as ca
import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.lunar_orientation import rotating_lunar_gravity
from orbitect.models.perturbations import Perturbed

MU = EARTH_MOON.mu
RADIUS_KM = 1738.0  # the field's reference radius
GM_KM3S2 = 4902.8001224453


def polar(altitude_km: float) -> np.ndarray:
    r = float(units.length_to_nd(RADIUS_KM + altitude_km))
    return np.array([1.0 - MU, 0.0, r, 0.0, 0.3, 0.0])


def test_over_the_pole_it_is_the_moons_oblateness() -> None:
    term = rotating_lunar_gravity(2)
    a = np.array(term.acceleration(0.0, polar(100.0)), dtype=float)
    # Over a pole the J2 term is -(3/2) J2 GM R^2 / r^4 (1 - 3 sin^2 of the
    # latitude) along the radius: 3 J2 GM R^2 / r^4, outward, since an oblate
    # Moon has less mass under its poles.
    j2 = 2.0322e-4
    r = RADIUS_KM + 100.0
    expected = 3.0 * j2 * GM_KM3S2 * RADIUS_KM**2 / r**4
    assert units.accel_to_kms2(np.linalg.norm(a)) == pytest.approx(expected, rel=2e-2)
    assert a[2] > 0.0 and abs(a[2]) > 10.0 * np.hypot(a[0], a[1])


def test_the_jacobian_matches_finite_differences() -> None:
    model = Perturbed(CR3BP(MU), [rotating_lunar_gravity(4)])
    x = polar(100.0) + np.array([1e-4, 2e-4, 0.0, 0.0, 0.0, 0.1])
    analytic = model.jacobian(0.0, x)
    step = 1e-7
    numeric = np.column_stack(
        [
            (model.rhs(0.0, x + step * e) - model.rhs(0.0, x - step * e)) / (2.0 * step)
            for e in np.eye(6)
        ]
    )
    assert np.abs(analytic - numeric).max() < 1e-7 * np.abs(numeric).max()


def test_numbers_and_symbols_agree() -> None:
    model = Perturbed(CR3BP(MU), [rotating_lunar_gravity(4)])
    x = polar(200.0)
    symbols = ca.SX.sym("x", 6)
    f = ca.Function(
        "f", [symbols], [ca.vertcat(*model.equations(0.0, list(ca.vertsplit(symbols))))]
    )
    assert np.asarray(f(x)).ravel() == pytest.approx(model.rhs(0.0, x), rel=1e-12, abs=1e-15)


def test_far_from_the_moon_it_hardly_matters_and_near_it_it_does() -> None:
    term = rotating_lunar_gravity(4)
    far = np.array([1.15, 0.0, 0.1, 0.0, 0.0, 0.0])
    near = polar(100.0)
    pull = lambda x: np.linalg.norm(np.array(term.acceleration(0.0, x), dtype=float))  # noqa: E731
    assert pull(far) < 1e-6 * pull(near)


def test_the_earth_facing_axis_points_at_the_earth() -> None:
    # C22 stretches the Moon toward the Earth: on the Earth-Moon line the extra
    # pull is outward along it, on either side.
    term = rotating_lunar_gravity(2)
    r = float(units.length_to_nd(RADIUS_KM + 100.0))
    toward = np.array(term.acceleration(0.0, [1.0 - MU - r, 0.0, 0.0, 0, 0, 0]), dtype=float)
    beyond = np.array(term.acceleration(0.0, [1.0 - MU + r, 0.0, 0.0, 0, 0, 0]), dtype=float)
    assert toward[0] == pytest.approx(-beyond[0], rel=1e-9)
    side = np.array(term.acceleration(0.0, [1.0 - MU, r, 0.0, 0, 0, 0]), dtype=float)
    # Along the line the equatorial bulge and the elongation add; across it they part.
    assert abs(toward[0]) > abs(side[1])


@pytest.mark.slow
def test_every_solver_takes_it_the_escape_with_it() -> None:
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.verify.benchmarks import escape_problem
    from orbitect.verify.feasibility import feasibility_report
    from orbitect.verify.pontryagin import pontryagin_report

    plain = escape_problem()
    start = solve(plain, burn_coast_guess(plain))
    lumpy = escape_problem(model=Perturbed(CR3BP(MU), [rotating_lunar_gravity(4)]))
    answer = solve(lumpy, start.as_guess())
    assert answer.success
    # 62,000 km from the Moon its uneven gravity is all but nothing.
    assert answer.delta_v_ms == pytest.approx(start.delta_v_ms, abs=0.01)
    assert feasibility_report(answer).passed
    report = pontryagin_report(answer)
    assert report.passed, str(report)
