"""The n-body model: closed-form cases without an ephemeris, then DE440 through SPICE."""

import casadi as ca
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbitect.core.frames import rotating_to_inertial
from orbitect.core.systems import EARTH_MOON
from orbitect.core.time import Epoch
from orbitect.models.base import SymbolicModel
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.ephemeris import (
    DE440_GM_KM3S2,
    ChebyshevTrack,
    CircularTrack,
    EphemerisModel,
    PointMass,
    spice_position,
)
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Cost, Guess, Problem, solve_on_mesh
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate.propagator import propagate

MU = EARTH_MOON.mu
HALO = load_orbit("halo_l2_southern")
DAY = 86400.0 / EARTH_MOON.TU_s


def circular_model(*, fitted: bool = False, sun: BCR4BP | None = None) -> EphemerisModel:
    """The Earth at the center, the Moon on the CR3BP's circle, and perhaps a Sun."""
    moon: CircularTrack | ChebyshevTrack = CircularTrack(1.0, 1.0)
    if fitted:
        moon = ChebyshevTrack.fit(moon.position, -1.0, 9.0, segment=1.0, degree=16)
    others = [PointMass("MOON", MU, moon)]
    if sun is not None:
        # The Sun circles the barycenter, which circles the Earth.
        class SunFromEarth:
            def position(self, t):
                orbit = CircularTrack(sun.sun_distance, sun.sun_rate + 1.0, sun.sun_phase)
                pa, pb = orbit.position(t), CircularTrack(MU, 1.0).position(t)
                return pa[0] + pb[0], pa[1] + pb[1], 0.0 * t

            def velocity(self, t):
                raise NotImplementedError

            def acceleration(self, t):
                raise NotImplementedError

        others.append(PointMass("SUN", sun.sun_mass, SunFromEarth()))
    return EphemerisModel(center=PointMass("EARTH", 1.0 - MU), others=tuple(others))


def earth_centered(x_rot: np.ndarray, t: float) -> np.ndarray:
    """A CR3BP rotating-frame state as an Earth-centered inertial one."""
    earth = rotating_to_inertial([-MU, 0, 0, 0, 0, 0], t)
    return rotating_to_inertial(x_rot, t) - earth


# --- Tracks -----------------------------------------------------------------------------


def test_chebyshev_track_reproduces_its_source() -> None:
    circle = CircularTrack(1.3, 0.9, 0.4)
    track = ChebyshevTrack.fit(circle.position, 0.0, 10.0, segment=1.25, degree=14)
    assert track.coefficients.shape == (8, 15, 3)
    assert (track.start, track.end) == (0.0, 10.0)
    assert track.fit_error < 1e-13
    for t in np.linspace(0.0, 10.0, 41):
        np.testing.assert_allclose(track.position(t), circle.position(t), atol=1e-13)
        np.testing.assert_allclose(track.velocity(t), circle.velocity(t), atol=1e-11)
        np.testing.assert_allclose(track.acceleration(t), circle.acceleration(t), atol=1e-9)
    # Too low a degree shows up in the measured fit error.
    rough = ChebyshevTrack.fit(circle.position, 0.0, 10.0, segment=5.0, degree=4)
    assert 1e-3 < rough.fit_error < 1.0


def test_track_on_symbols_is_the_same_function() -> None:
    circle = CircularTrack(1.3, 0.9, 0.4)
    track = ChebyshevTrack.fit(circle.position, 0.0, 10.0, segment=1.25, degree=14)
    t = ca.SX.sym("t")
    position = ca.vertcat(*track.position(t))
    evaluate = ca.Function("p", [t], [position, ca.jacobian(position, t)])
    for time in np.linspace(0.05, 9.95, 37):
        value, rate = (np.array(v).ravel() for v in evaluate(time))
        np.testing.assert_allclose(value, track.position(time), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(rate, track.velocity(time), rtol=1e-11, atol=1e-12)
    # One segment needs no switching.
    single = ChebyshevTrack.fit(circle.position, 0.0, 1.0, segment=1.0, degree=10)
    value = ca.Function("p", [t], [ca.vertcat(*single.position(t))])(0.3)
    np.testing.assert_allclose(np.array(value).ravel(), circle.position(0.3), atol=1e-12)


def test_track_refuses_times_outside_its_span_and_bad_input() -> None:
    circle = CircularTrack(1.0, 1.0)
    track = ChebyshevTrack.fit(circle.position, 0.0, 2.0, segment=1.0, degree=8)
    with pytest.raises(ValueError, match="outside the track's span"):
        track.position(2.5)
    with pytest.raises(ValueError, match="outside the track's span"):
        track.velocity(-0.5)
    with pytest.raises(ValueError, match="later than start"):
        ChebyshevTrack.fit(circle.position, 1.0, 1.0, segment=1.0)
    with pytest.raises(ValueError, match="degree"):
        ChebyshevTrack.fit(circle.position, 0.0, 1.0, segment=1.0, degree=0)
    with pytest.raises(ValueError, match="shape"):
        ChebyshevTrack(0.0, 1.0, np.zeros((2, 5)))
    with pytest.raises(ValueError, match="segment"):
        ChebyshevTrack(0.0, 0.0, np.zeros((2, 5, 3)))


# --- The model against closed forms ------------------------------------------------------


@pytest.mark.parametrize("fitted", [False, True], ids=["analytic track", "fitted track"])
def test_two_bodies_on_circles_are_the_cr3bp(fitted: bool) -> None:
    # The Earth and the Moon on the CR3BP's circle, with the Earth at the
    # center: the same physics in another frame. One halo period.
    model = circular_model(fitted=fitted)
    assert isinstance(model, SymbolicModel)
    tf = HALO.period
    flown = propagate(model, earth_centered(HALO.x0, 0.0), (0.0, tf)).x[-1]
    reference = propagate(CR3BP(MU), HALO.x0, (0.0, tf)).x[-1]
    np.testing.assert_allclose(flown, earth_centered(reference, tf), rtol=0, atol=2e-10)
    # And back through the model's own rotating frame.
    np.testing.assert_allclose(model.to_rotating(flown, tf), reference, rtol=0, atol=2e-10)
    for units in ("pulsating", "fixed"):
        there = model.from_rotating(HALO.x0, 0.7, units=units)
        np.testing.assert_allclose(there, earth_centered(HALO.x0, 0.7), atol=1e-13)
        np.testing.assert_allclose(model.to_rotating(there, 0.7, units=units), HALO.x0, atol=1e-13)


def test_with_a_sun_on_a_circle_it_is_nearly_the_bicircular_model() -> None:
    # The four-body model takes the frame's origin to fall as the barycenter
    # does; here the origin is the Earth and falls as the Earth does, pulled by
    # the Moon and the Sun. The two differ by the Sun's tide across the 4,700
    # km between them, which the bicircular model leaves out.
    sun = BCR4BP.from_system(sun_phase_deg=40.0)
    model = circular_model(sun=sun)
    tf = 2.0
    flown = propagate(model, earth_centered(HALO.x0, 0.0), (0.0, tf)).x[-1]
    bicircular = propagate(sun, HALO.x0, (0.0, tf)).x[-1]
    plain = propagate(CR3BP(MU), HALO.x0, (0.0, tf)).x[-1]
    gap = np.abs(flown - earth_centered(bicircular, tf)).max()
    sun_effect = np.abs(bicircular - plain).max()
    assert sun_effect > 1e-3
    assert gap < 0.05 * sun_effect


@pytest.mark.parametrize("fitted", [False, True], ids=["analytic track", "fitted track"])
def test_jacobian_and_symbolic_equations(fitted: bool) -> None:
    model = circular_model(fitted=fitted, sun=None)
    rng = np.random.default_rng(5)
    t_sym = ca.SX.sym("t")
    x_sym = ca.SX.sym("x", 6)
    rate = ca.vertcat(*model.equations(t_sym, [x_sym[i] for i in range(6)]))
    symbolic = ca.Function("f", [t_sym, x_sym], [rate, ca.jacobian(rate, x_sym)])
    for _ in range(12):
        t = rng.uniform(0.0, 8.0)
        x = np.concatenate([rng.uniform(-1.5, 1.5, 3), rng.uniform(-1.0, 1.0, 3)])
        if (
            min(np.linalg.norm(x[:3]), np.linalg.norm(x[:3] - model.body_state("MOON", t)[:3]))
            < 0.1
        ):
            continue
        analytic = model.jacobian(t, x)
        numeric = np.empty((6, 6))
        for j in range(6):
            step = x.astype(complex)
            step[j] += 1e-30j
            numeric[:, j] = np.imag(np.array(model.equations(t, list(step)))) / 1e-30
        np.testing.assert_allclose(analytic, numeric, rtol=1e-11, atol=1e-11)
        value, jac = (np.array(v) for v in symbolic(t, x))
        np.testing.assert_allclose(value.ravel(), model.rhs(t, x), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(jac, analytic, rtol=1e-10, atol=1e-10)
        h = 1e-6
        central = np.column_stack(
            [(model.rhs(t, x + h * e) - model.rhs(t, x - h * e)) / (2 * h) for e in np.eye(6)]
        )
        np.testing.assert_allclose(analytic, central, rtol=1e-6, atol=1e-6)


def test_bodies_by_name_and_bad_models() -> None:
    model = circular_model()
    assert model.body("moon").gm == MU and model.body("EARTH").track is None
    np.testing.assert_array_equal(model.body_state("EARTH", 1.0), np.zeros(6))
    np.testing.assert_allclose(
        model.body_state("MOON", 0.0), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-15
    )
    with pytest.raises(KeyError, match="no body named"):
        model.body("MARS")
    with pytest.raises(ValueError, match="not tied to a date"):
        model.date(0.0)
    with pytest.raises(ValueError, match="no track"):
        EphemerisModel(center=PointMass("EARTH", 1.0, CircularTrack(1.0, 1.0)), others=())
    with pytest.raises(ValueError, match="needs a track"):
        EphemerisModel(center=PointMass("EARTH", 1.0), others=(PointMass("MOON", 0.01),))
    with pytest.raises(ValueError, match="shape"):
        model.rhs(0.0, np.zeros(5))


# --- DE440 through SPICE ------------------------------------------------------------------
# These need the optional ephemeris extra, which brings the kernels as packages.


@pytest.fixture(scope="module")
def de440() -> EphemerisModel:
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    return EphemerisModel.from_spice(Epoch.from_utc("2026-12-01T00:00:00"), 30.0)


@pytest.mark.network
def test_tracks_match_spice_to_a_millimetre(de440: EphemerisModel) -> None:
    assert [body.name for body in de440.others] == ["MOON", "SUN"]
    assert de440.center.name == "EARTH" and de440.frame == "J2000"
    for body in de440.others:
        assert isinstance(body.track, ChebyshevTrack)
        assert body.track.fit_error * EARTH_MOON.LU_km < 1e-5  # 1 cm, in km
    rng = np.random.default_rng(8)
    for t in rng.uniform(-1.0 * DAY, 31.0 * DAY, 25):
        seconds = de440.epoch.tdb + t * EARTH_MOON.TU_s
        for name in ("MOON", "SUN"):
            mine = de440.body_state(name, t)[:3] * EARTH_MOON.LU_km
            np.testing.assert_allclose(mine, spice_position(name, seconds), rtol=0, atol=1e-5)
    # Velocity, against SPICE's own.
    import spiceypy

    spice_position("MOON", 0.0)  # makes this package's kernels the loaded ones
    state, _ = spiceypy.spkezr("MOON", de440.epoch.tdb + 3.0e5, "J2000", "NONE", "EARTH")
    mine = de440.body_state("MOON", 3.0e5 / EARTH_MOON.TU_s)[3:] * EARTH_MOON.VU_kms
    np.testing.assert_allclose(mine, state[3:], rtol=0, atol=1e-9)
    assert de440.date(0.0).utc(0) == "2026-12-01T00:00:00"
    assert de440.date(DAY).utc(0) == "2026-12-02T00:00:00"
    unit_gm = EARTH_MOON.LU_km**3 / EARTH_MOON.TU_s**2
    assert de440.body("MOON").gm == pytest.approx(DE440_GM_KM3S2["MOON"] / unit_gm, rel=1e-15)


@pytest.mark.network
def test_matches_an_independent_integration_on_spice_itself(de440: EphemerisModel) -> None:
    # The same equations written the plain way, in km and s, asking SPICE for
    # the bodies at every step. Ten days from the halo's starting state.
    gm = DE440_GM_KM3S2
    epoch = de440.epoch.tdb

    def plain(t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        acc = -gm["EARTH"] * r / np.linalg.norm(r) ** 3
        for name in ("MOON", "SUN"):
            s = spice_position(name, epoch + t)
            acc += gm[name] * ((s - r) / np.linalg.norm(s - r) ** 3 - s / np.linalg.norm(s) ** 3)
        return np.concatenate([y[3:], acc])

    x0 = de440.from_rotating(HALO.x0, 0.0)
    scale = np.array([EARTH_MOON.LU_km] * 3 + [EARTH_MOON.VU_kms] * 3)
    days = 10.0
    mine = propagate(de440, x0, (0.0, days * DAY)).x[-1] * scale
    reference = solve_ivp(
        plain, (0.0, days * 86400.0), x0 * scale, method="DOP853", rtol=1e-12, atol=1e-9
    ).y[:, -1]
    assert np.linalg.norm(mine[:3] - reference[:3]) < 1e-3  # 1 m after ten days
    assert np.linalg.norm(mine[3:] - reference[3:]) < 1e-8


@pytest.mark.network
def test_the_real_moon_is_not_on_a_circle(de440: EphemerisModel) -> None:
    # In pulsating units the Moon sits at 1 - mu at every date; in fixed units
    # it wanders with its eccentric orbit.
    distances = []
    for t in np.linspace(0.0, 28.0 * DAY, 29):
        moon = de440.body_state("MOON", t)
        pinned = de440.to_rotating(moon, t)
        np.testing.assert_allclose(pinned, [1 - MU, 0, 0, 0, 0, 0], atol=1e-12)
        distances.append(de440.to_rotating(moon, t, units="fixed")[0] + MU)
    assert 0.90 < min(distances) < 0.95 and 1.02 < max(distances) < 1.06
    # A halo state keeps its place relative to the Moon through the round trip.
    back = de440.to_rotating(de440.from_rotating(HALO.x0, 5.0 * DAY), 5.0 * DAY)
    np.testing.assert_allclose(back, HALO.x0, atol=1e-13)


@pytest.mark.network
def test_from_spice_refuses_what_it_cannot_build() -> None:
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    epoch = Epoch.from_utc("2026-12-01T00:00:00")
    with pytest.raises(ValueError, match="must be one of the bodies"):
        EphemerisModel.from_spice(epoch, 5.0, center="MARS BARYCENTER")
    with pytest.raises(ValueError, match="no gravitational parameter"):
        EphemerisModel.from_spice(epoch, 5.0, bodies=("EARTH", "MOON", "PLUTO BARYCENTER"))
    with pytest.raises(ValueError, match="days"):
        EphemerisModel.from_spice(epoch, 0.0)
    moon_centered = EphemerisModel.from_spice(epoch, 5.0, center="MOON")
    assert [b.name for b in moon_centered.others] == ["EARTH", "SUN"]
    # The same state flown about either center. Each takes its center to fall
    # as point masses pull it, and the real Moon is also pulled by the Earth's
    # oblateness and the planets, so the two differ by tens of metres after
    # three days: a modeling difference, not a numerical one.
    x0 = moon_centered.from_rotating(HALO.x0, 0.0)
    earth_centered_model = EphemerisModel.from_spice(epoch, 5.0)
    y0 = earth_centered_model.from_rotating(HALO.x0, 0.0)
    a = propagate(moon_centered, x0, (0.0, 3.0 * DAY)).x[-1]
    b = propagate(earth_centered_model, y0, (0.0, 3.0 * DAY)).x[-1]
    moon = earth_centered_model.body_state("MOON", 3.0 * DAY)
    gap_km = np.linalg.norm((a + moon - b)[:3]) * EARTH_MOON.LU_km
    assert 1e-3 < gap_km < 0.1


# --- Through the optimizer ----------------------------------------------------------------


def collocation_gap(model: EphemerisModel, x0: np.ndarray, intervals: int) -> float:
    """Collocate a day and a half with thrust locked off; compare with the propagator."""
    tf = 1.5 * DAY
    truth = propagate(model, x0, (0.0, tf)).x[-1]
    problem = Problem(
        model=AccelerationControl(model),
        x0=x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(3),
        control_upper=np.zeros(3),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, intervals + 1)
    start = propagate(model, x0, (0.0, tf), t_eval=t)
    sol = solve_on_mesh(
        problem, Guess(t, start.x, np.zeros((t.size, 3))), mesh=intervals, tol=1e-12
    )
    assert sol.success, sol.status
    return float(np.abs(sol.x[-1] - truth).max())


def test_collocation_integrates_the_same_model_as_the_propagator() -> None:
    # Fitted tracks, so the optimizer's symbolic equations go through the
    # segment switching. Fourth order, as for every other model.
    model = circular_model(fitted=True)
    x0 = earth_centered(HALO.x0, 0.0)
    coarse, fine = collocation_gap(model, x0, 20), collocation_gap(model, x0, 40)
    assert fine < 1e-6
    assert 12.0 < coarse / fine < 20.0


@pytest.mark.network
def test_collocation_integrates_the_ephemeris(de440: EphemerisModel) -> None:
    x0 = de440.from_rotating(HALO.x0, 0.0)
    coarse, fine = collocation_gap(de440, x0, 20), collocation_gap(de440, x0, 40)
    assert fine < 1e-6
    assert 12.0 < coarse / fine < 20.0
