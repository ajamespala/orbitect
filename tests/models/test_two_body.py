import math

import numpy as np
import pytest

from orbitect.core.bodies import EARTH
from orbitect.models import two_body
from orbitect.models.base import Model
from orbitect.models.two_body import J2, TwoBody, angular_momentum
from orbitect.orbits.elements import Elements, from_elements, to_elements
from orbitect.propagate import propagate

from tolerances import EPS

KEP = TwoBody()
OBLATE = J2.for_body(EARTH)


def sample_states(n: int, seed: int = 1) -> np.ndarray:
    """Random canonical states between 1 and 3 radii with order-one speeds."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(n, 3))
    r *= rng.uniform(1.0, 3.0, size=(n, 1)) / np.linalg.norm(r, axis=1, keepdims=True)
    return np.hstack([r, rng.uniform(-1.0, 1.0, size=(n, 3))])


STATES = sample_states(30)


def complex_step_jacobian(model: object, x: np.ndarray) -> np.ndarray:
    """df/dx by the complex-step method, using the model's arithmetic-only helpers."""
    h = 1e-30
    out = np.empty((6, 6))
    for j in range(6):
        xc = x.astype(complex)
        xc[j] += 1j * h
        acc = two_body._kepler_acceleration(xc[:3], model.mu)  # type: ignore[attr-defined]
        if isinstance(model, J2):
            acc = acc + two_body._j2_acceleration(xc[:3], model._k)
        out[:, j] = np.imag(np.concatenate([xc[3:], acc])) / h
    return out


def test_models_satisfy_the_interface() -> None:
    assert isinstance(KEP, Model)
    assert isinstance(OBLATE, Model)


def test_two_body_acceleration_is_inverse_square() -> None:
    np.testing.assert_allclose(
        KEP.rhs(0.0, [2, 0, 0, 0.1, 0.2, 0.3]), [0.1, 0.2, 0.3, -0.25, 0, 0], rtol=4 * EPS
    )


def test_j2_acceleration_matches_textbook_form() -> None:
    # Vallado eq. 8-30 form: a_xy = -mu x / r^3 * 1.5 J2 (R/r)^2 (1 - 5 z^2 / r^2),
    # a_z likewise with (3 - 5 z^2 / r^2).
    for x in STATES:
        r = x[:3]
        rn = np.linalg.norm(r)
        factor = 1.5 * EARTH.j2 / rn**2
        zr2 = (r[2] / rn) ** 2
        expected = -r / rn**3 * (1 + factor * np.array([1 - 5 * zr2, 1 - 5 * zr2, 3 - 5 * zr2]))
        np.testing.assert_allclose(OBLATE.rhs(0.0, x)[3:], expected, rtol=1e-13)


def test_j2_vanishes_with_zero_oblateness() -> None:
    plain = J2(mu=1.0, radius=1.0, j2=0.0)
    for x in STATES[:5]:
        np.testing.assert_array_equal(plain.rhs(0.0, x), KEP.rhs(0.0, x))
        np.testing.assert_array_equal(plain.jacobian(0.0, x), KEP.jacobian(0.0, x))


@pytest.mark.parametrize("model", [KEP, OBLATE, J2.for_body(EARTH, canonical=False)])
def test_jacobian_matches_complex_step_and_finite_differences(model: TwoBody | J2) -> None:
    scale_r = 1.0 if model.mu == 1.0 else EARTH.radius_km
    scale_v = 1.0 if model.mu == 1.0 else EARTH.VU_kms
    for x in STATES[:15] * np.array([scale_r] * 3 + [scale_v] * 3):
        analytic = model.jacobian(0.0, x)
        cs = complex_step_jacobian(model, x)
        np.testing.assert_allclose(analytic, cs, rtol=0, atol=64 * EPS * np.abs(cs).max())
        # Central differences, independent of the complex-step trick.
        fd = np.empty((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = 1e-6 * (scale_r if j < 3 else scale_v)
            fd[:, j] = (model.rhs(0.0, x + e) - model.rhs(0.0, x - e)) / (2 * e[j])
        np.testing.assert_allclose(analytic, fd, rtol=0, atol=1e-7 * np.abs(fd).max())


@pytest.mark.parametrize("model", [KEP, OBLATE])
def test_gravity_gradient_is_symmetric_and_trace_free(model: TwoBody | J2) -> None:
    # Both potentials satisfy Laplace's equation outside the body.
    for x in STATES:
        g = model.jacobian(0.0, x)[3:, :3]
        np.testing.assert_allclose(g, g.T, rtol=0, atol=8 * EPS * np.abs(g).max())
        assert abs(np.trace(g)) < 32 * EPS * np.abs(g).max()


def test_two_body_conserves_energy_and_angular_momentum() -> None:
    # Roadmap gate. Eccentric inclined orbit, 10 revolutions in canonical units.
    r0, v0 = from_elements(Elements(a=2.0, e=0.6, i=1.0, raan=0.3, argp=2.0, nu=0.5), 1.0)
    period = 2 * math.pi * 2.0**1.5
    traj = propagate(KEP, np.concatenate([r0, v0]), (0.0, 10 * period))
    energy = KEP.energy(traj.x)
    np.testing.assert_allclose(energy[0], -1 / (2 * 2.0), rtol=4 * EPS)
    assert np.abs(energy - energy[0]).max() < 1e-12
    h = angular_momentum(traj.x)
    assert np.abs(h - h[0]).max() < 1e-12
    # A Kepler orbit closes: back at the start after ten periods (measured 1.3e-10).
    assert np.abs(traj.x[-1] - traj.x[0]).max() < 1e-9


def test_j2_conserves_energy_and_polar_angular_momentum() -> None:
    # Roadmap gate. J2 is symmetric about the spin axis and time-independent, so the
    # energy (with the J2 potential) and h_z are conserved; h_x and h_y are not.
    r0, v0 = from_elements(Elements(a=1.2, e=0.05, i=0.9, raan=0.3, argp=2.0, nu=0.5), 1.0)
    traj = propagate(OBLATE, np.concatenate([r0, v0]), (0.0, 200.0))
    energy = OBLATE.energy(traj.x)
    assert np.abs(energy - energy[0]).max() < 1e-12
    h = angular_momentum(traj.x)
    assert np.ptp(h[:, 2]) < 1e-12
    assert np.ptp(h[:, 0]) > 1e-4


def test_j2_nodal_regression_matches_first_order_theory() -> None:
    # Analytic limit: d(raan)/dt = -1.5 n J2 (R/p)^2 cos(i). An 800 km orbit at 98.6
    # degrees is near sun-synchronous, about +0.986 degrees per day. First-order
    # theory neglects terms of relative size J2, so agreement is about 0.2 percent.
    a = (EARTH.radius_km + 800.0) / EARTH.radius_km
    e, inc = 0.001, math.radians(98.6)
    r0, v0 = from_elements(Elements(a=a, e=e, i=inc, raan=1.0, argp=0.5, nu=0.0), 1.0)
    n = a**-1.5
    revolutions = 30
    span = revolutions * 2 * math.pi / n
    traj = propagate(
        OBLATE, np.concatenate([r0, v0]), (0.0, span), t_eval=np.linspace(0, span, 31)
    )
    raan = np.unwrap([to_elements(x[:3], x[3:], 1.0).raan for x in traj.x])
    rate = (raan[-1] - raan[0]) / span
    theory = -1.5 * n * EARTH.j2 / (a * (1 - e * e)) ** 2 * math.cos(inc)
    np.testing.assert_allclose(rate, theory, rtol=5e-3)
    deg_per_day = math.degrees(rate) / EARTH.TU_s * 86400
    np.testing.assert_allclose(deg_per_day, 0.9856, rtol=5e-3)


def test_bad_parameters_and_shapes() -> None:
    with pytest.raises(ValueError):
        TwoBody(mu=0.0)
    with pytest.raises(ValueError):
        J2(mu=1.0, radius=0.0, j2=1e-3)
    with pytest.raises(ValueError):
        KEP.rhs(0.0, np.zeros(5))
