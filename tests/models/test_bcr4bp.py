"""The bicircular four-body model: its equations, derivatives and limits."""

import math

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbitect.core.bodies import AU_KM, SUN
from orbitect.core.frames import inertial_to_rotating, rotating_to_inertial
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import SymbolicModel
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate.propagator import propagate

from tolerances import EPS

MU = EARTH_MOON.mu
SUN_MODEL = BCR4BP.from_system(sun_phase_deg=40.0)


def sample_states(n: int, seed: int = 1) -> np.ndarray:
    """Random states out to 4 LU, at least 0.05 LU from both primaries."""
    rng = np.random.default_rng(seed)
    out: list[np.ndarray] = []
    while len(out) < n:
        x = rng.uniform(-4.0, 4.0, size=6)
        d1 = np.linalg.norm(x[:3] - [-MU, 0, 0])
        d2 = np.linalg.norm(x[:3] - [1 - MU, 0, 0])
        if min(d1, d2) > 0.05:
            out.append(x)
    return np.array(out)


STATES = sample_states(30)
TIMES = np.linspace(-20.0, 60.0, 30)


# --- Settings -----------------------------------------------------------------------


def test_earth_moon_values() -> None:
    model = BCR4BP.from_system()
    gm = EARTH_MOON.LU_km**3 / EARTH_MOON.TU_s**2
    assert model.mu == MU
    assert model.sun_mass == pytest.approx(SUN.mu_km3s2 / gm, rel=4 * EPS)
    assert model.sun_distance == pytest.approx(AU_KM / EARTH_MOON.LU_km, rel=4 * EPS)
    # About 328,900 Earth-Moon masses at about 384 Earth-Moon distances.
    assert model.sun_mass == pytest.approx(328900.56, rel=1e-7)
    assert model.sun_distance == pytest.approx(383.876, rel=1e-5)
    # Kepler's third law puts the Sun's inertial period at one sidereal year.
    year_days = 2 * math.pi / (model.sun_rate + 1.0) * EARTH_MOON.TU_s / 86400.0
    assert year_days == pytest.approx(365.256, abs=1e-3)
    # The catalog's time unit makes the month 27.85 days, so the model's synodic
    # month is 30.15 days where the real one is 29.53.
    assert model.sun_period * EARTH_MOON.TU_s / 86400.0 == pytest.approx(30.150, abs=1e-3)


def test_sun_phase_is_a_named_setting() -> None:
    model = BCR4BP.from_system(sun_phase_deg=90.0)
    assert model.sun_phase == pytest.approx(math.pi / 2)
    np.testing.assert_allclose(model.sun_position(0.0), [0.0, model.sun_distance, 0.0], atol=1e-12)
    # The Sun goes around clockwise, back to its place after one synodic month.
    assert model.sun_rate < 0.0
    quarter = model.sun_position(model.sun_period / 4)
    np.testing.assert_allclose(quarter, [model.sun_distance, 0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(
        model.sun_position(model.sun_period), model.sun_position(0.0), atol=1e-10
    )
    moved = model.with_sun_phase(1.0)
    assert moved.sun_phase == 1.0
    assert (moved.mu, moved.sun_mass, moved.sun_distance, moved.sun_rate) == (
        model.mu,
        model.sun_mass,
        model.sun_distance,
        model.sun_rate,
    )
    # A later start is the same as a later phase.
    x, shift = STATES[0], 3.7
    later = model.with_sun_phase(float(model.sun_angle(shift)))
    np.testing.assert_allclose(model.rhs(shift + 1.2, x), later.rhs(1.2, x), rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mu": 0.0},
        {"mu": 0.7},
        {"sun_mass": -1.0},
        {"sun_mass": math.inf},
        {"sun_distance": 0.0},
        {"sun_phase": math.nan},
        {"sun_rate": math.inf},
    ],
)
def test_rejects_bad_settings(kwargs: dict[str, float]) -> None:
    settings = {"mu": MU, "sun_mass": 3e5, "sun_distance": 380.0, **kwargs}
    with pytest.raises(ValueError):
        BCR4BP(**settings)
    with pytest.raises(ValueError):
        BCR4BP.from_system(sun_scale=1.5)


def test_default_rate_follows_keplers_third_law() -> None:
    model = BCR4BP(mu=0.1, sun_mass=1000.0, sun_distance=50.0)
    assert model.sun_rate == pytest.approx(math.sqrt(1001.0 / 50.0**3) - 1.0, rel=4 * EPS)
    assert BCR4BP(mu=0.1, sun_mass=1000.0, sun_distance=50.0, sun_rate=-0.5).sun_rate == -0.5


# --- Limits ---------------------------------------------------------------------------


def test_reduces_to_the_cr3bp_without_the_sun() -> None:
    cr3bp = CR3BP(MU)
    for model in (BCR4BP.from_system(sun_scale=0.0), BCR4BP(MU, 0.0, 383.9, 1.0)):
        for t, x in zip(TIMES, STATES, strict=True):
            np.testing.assert_array_equal(model.rhs(t, x), cr3bp.rhs(t, x))
            np.testing.assert_array_equal(model.jacobian(t, x), cr3bp.jacobian(t, x))
            assert model.jacobi_rate(t, x) == 0.0
            np.testing.assert_array_equal(model.time_derivative(t, x), np.zeros(6))


def test_approaches_the_cr3bp_as_the_sun_shrinks() -> None:
    # The Sun's term is linear in its mass, so the difference from the CR3BP
    # falls in proportion.
    cr3bp = CR3BP(MU)
    t, x = 2.0, STATES[3]
    gaps = []
    for scale in (1.0, 1e-3, 1e-6):
        model = BCR4BP.from_system(sun_phase_deg=40.0, sun_scale=scale)
        gaps.append(np.abs(model.rhs(t, x) - cr3bp.rhs(t, x)).max())
    assert gaps[0] > 1e-3
    assert gaps[1] == pytest.approx(1e-3 * gaps[0], rel=1e-9)
    assert gaps[2] == pytest.approx(1e-6 * gaps[0], rel=1e-6)

    # Along a trajectory too: a halo flown for one period.
    halo = load_orbit("halo_l2_southern")
    ref = propagate(cr3bp, halo.x0, (0.0, halo.period)).x[-1]
    ends = [
        propagate(BCR4BP.from_system(sun_scale=s), halo.x0, (0.0, halo.period)).x[-1]
        for s in (1e-6, 1e-8)
    ]
    errors = [np.abs(end - ref).max() for end in ends]
    assert errors[0] < 1e-5
    assert errors[1] < 2e-2 * errors[0]


def test_tide_matches_its_leading_term() -> None:
    # Near the origin the Sun's term is the tide m_s / a^3 (3 (r.s) s - r), with
    # s the unit vector to the Sun; the next term is smaller by |r| / a.
    model = BCR4BP.from_system(sun_phase_deg=0.0)
    k = model.sun_mass / model.sun_distance**3
    r = np.array([0.3, -0.2, 0.1])
    got = model.rhs(0.0, [*r, 0, 0, 0])[3:] - CR3BP(MU).rhs(0.0, [*r, 0, 0, 0])[3:]
    np.testing.assert_allclose(got, k * np.array([2 * r[0], -r[1], -r[2]]), rtol=5e-3)
    # At the barycenter the Sun pulls the frame and the spacecraft alike.
    at_origin = model.rhs(0.0, np.zeros(6)) - CR3BP(MU).rhs(0.0, np.zeros(6))
    np.testing.assert_array_equal(at_origin, np.zeros(6))


def test_battin_form_equals_the_plain_difference() -> None:
    # The plain difference of the two pulls loses about three digits to
    # cancellation, so it agrees to 1e-12 of the larger terms, not of the result.
    model = SUN_MODEL
    cr3bp = CR3BP(MU)
    for t, x in zip(TIMES, STATES, strict=True):
        s = model.sun_position(t)
        d = x[:3] - s
        plain = -model.sun_mass * (d / np.linalg.norm(d) ** 3 + s / model.sun_distance**3)
        got = model.rhs(t, x)[3:] - cr3bp.rhs(t, x)[3:]
        np.testing.assert_allclose(got, plain, rtol=0, atol=1e-12)


# --- Derivatives ----------------------------------------------------------------------


def test_jacobian_matches_complex_step() -> None:
    # Complex step has no subtraction error, so it checks the analytic Jacobian
    # to rounding level.
    h = 1e-30
    for t, x in zip(TIMES, STATES, strict=True):
        analytic = SUN_MODEL.jacobian(t, x)
        numeric = np.empty((6, 6))
        for j in range(6):
            xc = x.astype(complex)
            xc[j] += 1j * h
            numeric[:, j] = np.imag(np.array(SUN_MODEL.equations(t, xc))) / h
        np.testing.assert_allclose(analytic, numeric, rtol=1e-11, atol=1e-11)


def test_jacobian_matches_finite_differences() -> None:
    # Central differences with h = 1e-6: truncation h^2 |f'''| and rounding eps / h
    # are both near 1e-9 away from the primaries.
    h = 1e-6
    for t, x in zip(TIMES[:10], STATES[:10], strict=True):
        numeric = np.empty((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = h
            numeric[:, j] = (SUN_MODEL.rhs(t, x + e) - SUN_MODEL.rhs(t, x - e)) / (2 * h)
        np.testing.assert_allclose(SUN_MODEL.jacobian(t, x), numeric, rtol=1e-6, atol=1e-6)


def test_sun_part_of_jacobian_is_symmetric_and_trace_free() -> None:
    # The Sun's pull is a gradient of a harmonic potential.
    for t, x in zip(TIMES, STATES, strict=True):
        part = (SUN_MODEL.jacobian(t, x) - CR3BP(MU).jacobian(t, x))[3:, :3]
        np.testing.assert_allclose(part, part.T, rtol=0, atol=1e-18)
        assert abs(np.trace(part)) < 1e-15


def test_time_derivative_matches_complex_step() -> None:
    h = 1e-30
    for t, x in zip(TIMES, STATES, strict=True):
        numeric = np.imag(np.array(SUN_MODEL.equations(t + 1j * h, list(x)))) / h
        np.testing.assert_allclose(SUN_MODEL.time_derivative(t, x), numeric, rtol=1e-9, atol=1e-13)


def test_symbolic_equations_and_jacobian_match_the_numeric_ones() -> None:
    assert isinstance(SUN_MODEL, SymbolicModel)
    t = ca.SX.sym("t")
    x = ca.SX.sym("x", 6)
    rate = ca.vertcat(*SUN_MODEL.equations(t, [x[i] for i in range(6)]))
    f = ca.Function("f", [t, x], [rate, ca.jacobian(rate, x), ca.jacobian(rate, t)])
    for time, state in zip(TIMES, STATES, strict=True):
        value, jac, by_time = (np.array(v) for v in f(time, state))
        np.testing.assert_allclose(
            value.ravel(), SUN_MODEL.rhs(time, state), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(jac, SUN_MODEL.jacobian(time, state), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            by_time.ravel(), SUN_MODEL.time_derivative(time, state), rtol=1e-9, atol=1e-13
        )


def test_acceleration_is_the_gradient_of_the_pseudo_potential() -> None:
    h = 1e-6
    for t, x in zip(TIMES[:10], STATES[:10], strict=True):
        r = x[:3]
        grad = [
            (SUN_MODEL.pseudo_potential(t, r + h * e) - SUN_MODEL.pseudo_potential(t, r - h * e))
            / (2 * h)
            for e in np.eye(3)
        ]
        acc = SUN_MODEL.rhs(t, [*r, 0, 0, 0])[3:]
        np.testing.assert_allclose(acc, grad, rtol=1e-7, atol=1e-7)


# --- Flight ---------------------------------------------------------------------------


def test_state_transition_matrix_matches_finite_differences() -> None:
    # The propagator integrates the variational equations with the model's
    # Jacobian at the right time. Half a halo period, which grows a change tenfold.
    halo = load_orbit("halo_l2_southern")
    span = (1.3, 1.3 + 0.5 * halo.period)
    base = propagate(SUN_MODEL, halo.x0, span, stm=True)
    assert base.stm is not None
    h = 1e-7
    numeric = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        plus = propagate(SUN_MODEL, halo.x0 + e, span).x[-1]
        minus = propagate(SUN_MODEL, halo.x0 - e, span).x[-1]
        numeric[:, j] = (plus - minus) / (2 * h)
    np.testing.assert_allclose(base.stm[-1], numeric, rtol=2e-5, atol=2e-5)


def test_jacobi_constant_changes_at_the_stated_rate() -> None:
    # dC/dt along a coast is the model's jacobi_rate; integrate both.
    halo = load_orbit("halo_l2_southern")
    # Stored at the integrator's own steps, capped so the trapezoid sum is fine
    # enough at perilune.
    out = propagate(SUN_MODEL, halo.x0, (0.0, 3.0), max_step=4e-4)
    c = SUN_MODEL.jacobi_constant(out.x)
    rate = np.array([SUN_MODEL.jacobi_rate(t, x) for t, x in zip(out.t, out.x, strict=True)])
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(out.t))])
    assert np.ptp(c) > 1e-4  # the Sun does change it
    np.testing.assert_allclose(c - c[0], integral, rtol=0, atol=2e-7)


def test_matches_an_independent_inertial_four_body_integration() -> None:
    # The same physics written in a frame that does not turn, centered on the
    # barycenter: the Earth and the Moon on their circle, the Sun on its own at
    # its inertial rate, and the Sun's pull on the origin subtracted.
    model = SUN_MODEL
    n_sun = model.sun_rate + 1.0

    def inertial(t: float, y: np.ndarray) -> np.ndarray:
        c, s = math.cos(t), math.sin(t)
        earth = -MU * np.array([c, s, 0.0])
        moon = (1.0 - MU) * np.array([c, s, 0.0])
        angle = model.sun_phase + n_sun * t
        sun = model.sun_distance * np.array([math.cos(angle), math.sin(angle), 0.0])
        r = y[:3]
        acc = (
            -(1.0 - MU) * (r - earth) / np.linalg.norm(r - earth) ** 3
            - MU * (r - moon) / np.linalg.norm(r - moon) ** 3
            - model.sun_mass * (r - sun) / np.linalg.norm(r - sun) ** 3
            - model.sun_mass * sun / model.sun_distance**3
        )
        return np.concatenate([y[3:], acc])

    x0 = np.array([1.2, 0.1, 0.05, 0.05, -0.3, 0.02])
    tf = 12.0
    rot = propagate(model, x0, (0.0, tf), rtol=1e-12, atol=1e-12).x[-1]
    y0 = rotating_to_inertial(x0, 0.0)
    sol = solve_ivp(inertial, (0.0, tf), y0, method="DOP853", rtol=1e-12, atol=1e-12)
    expected = inertial_to_rotating(sol.y[:, -1], tf)
    # The inertial form subtracts two pulls of about 2.2, so it is good to about
    # 1e-12 per unit time; over 12 units both runs agree to 1e-9.
    np.testing.assert_allclose(rot, expected, rtol=0, atol=1e-9)
    # And the Sun matters over this span: the CR3BP ends somewhere else.
    assert np.abs(propagate(CR3BP(MU), x0, (0.0, tf)).x[-1] - rot).max() > 1e-3
