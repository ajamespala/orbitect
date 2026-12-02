"""Sunlight, shadows and gravity harmonics added to a model."""

import math

import casadi as ca
import numpy as np
import pytest

from orbitect.core.bodies import AU_KM, EARTH, MOON, SUN
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.ephemeris import CircularTrack, EphemerisModel, PointMass
from orbitect.models.perturbations import (
    SOLAR_PRESSURE_1AU_NM2,
    GravityHarmonics,
    Perturbed,
    Shadow,
    SolarRadiationPressure,
    shadow_factor,
    unnormalized,
)
from orbitect.models.thrust import AccelerationControl, ThrustWithMass
from orbitect.models.two_body import J2, TwoBody
from orbitect.optimize import Cost, Guess, Problem, solve_on_mesh
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate.propagator import propagate

MU = EARTH_MOON.mu
LU = EARTH_MOON.LU_km
HALO = load_orbit("halo_l2_southern")
SUN_MODEL = BCR4BP.from_system(sun_phase_deg=20.0)

# The Earth at the origin and the Sun 1 AU away on +x, in km: the geometry of
# an eclipse behind the Earth, with the shadow's axis along -x.
SUN_KM = (AU_KM, 0.0, 0.0)
HERE = (0.0, 0.0, 0.0)
GEO_KM = 42164.0


def earth_shadow(point_km: tuple[float, float, float], min_width: float = 1.0) -> float:
    return float(shadow_factor(point_km, HERE, SUN_KM, EARTH.radius_km, SUN.radius_km, min_width))


def disk_fraction(point_km: tuple[float, float, float]) -> float:
    """Visible fraction of the Sun's disk behind the Earth, from the overlap of two circles.

    The standard conical model (Montenbruck and Gill, section 3.4.2), as an
    independent reference for the smooth shadow.
    """
    r = np.array(point_km)
    to_sun, to_earth = np.array(SUN_KM) - r, -r
    a = math.asin(SUN.radius_km / np.linalg.norm(to_sun))
    b = math.asin(EARTH.radius_km / np.linalg.norm(to_earth))
    cosine = to_sun @ to_earth / (np.linalg.norm(to_sun) * np.linalg.norm(to_earth))
    c = math.acos(float(np.clip(cosine, -1.0, 1.0)))
    if c >= a + b:
        return 1.0
    if c <= b - a:
        return 0.0
    x = (c * c + a * a - b * b) / (2 * c)
    y = math.sqrt(max(a * a - x * x, 0.0))
    area = a * a * math.acos(x / a) + b * b * math.acos((c - x) / b) - c * y
    return 1.0 - area / (math.pi * a * a)


# --- The shadow ---------------------------------------------------------------------------


def test_shadow_is_dark_in_the_umbra_and_light_outside() -> None:
    # At the distance of a geostationary orbit the umbra is 6,184 km across
    # its radius and the penumbra reaches 6,576 km.
    assert earth_shadow((-GEO_KM, 0.0, 0.0)) == 0.0
    assert earth_shadow((-GEO_KM, 6000.0, 0.0)) == 0.0
    assert earth_shadow((-GEO_KM, 0.0, 6700.0)) == 1.0
    assert earth_shadow((-GEO_KM, 6380.0, 0.0)) == pytest.approx(0.5, abs=0.02)
    # Sunward of the Earth, and beside it, nothing is shadowed.
    assert earth_shadow((GEO_KM, 0.0, 0.0)) == 1.0
    assert earth_shadow((GEO_KM, 3000.0, 0.0)) == 1.0
    assert earth_shadow((0.0, GEO_KM, 0.0)) == 1.0
    # It rises steadily across the penumbra.
    across = [earth_shadow((-GEO_KM, y, 0.0)) for y in np.linspace(6100.0, 6700.0, 61)]
    assert across[0] == 0.0 and across[-1] == 1.0
    assert np.all(np.diff(across) >= 0.0)


def test_shadow_follows_the_overlap_of_the_two_disks() -> None:
    # The smooth edge is a quintic and the true one is the area two circles
    # share, which starts more steeply. At any one point they differ by up to
    # an eighth of full sunlight; averaged across the edge, which is what a
    # trajectory feels, by under a fiftieth. At the Earth's distances and at
    # the Moon's.
    for depth in (15_000.0, GEO_KM, 384_400.0):
        gaps = []
        for y in np.linspace(4000.0, 10_000.0, 601):
            point = (-depth, float(y), 0.0)
            gaps.append(earth_shadow(point) - disk_fraction(point))
        assert np.abs(gaps).max() < 0.125
        assert abs(np.mean(gaps)) < 0.02


def test_shadow_edge_keeps_a_least_width() -> None:
    # Just behind the Earth the true penumbra is a few km wide. The least
    # width keeps the edge from becoming a wall.
    just_behind = 200.0
    sharp = [earth_shadow((-just_behind, y, 0.0), 0.1) for y in (6375.0, 6381.0)]
    soft = [earth_shadow((-just_behind, y, 0.0), 50.0) for y in (6375.0, 6381.0)]
    assert sharp == [0.0, 1.0]
    assert 0.3 < soft[0] < soft[1] < 0.7


def test_a_geostationary_eclipse_lasts_seventy_minutes() -> None:
    # At an equinox the Sun is in the orbit's plane and the satellite crosses
    # the middle of the shadow. The Earth's disk spans 2 asin(R / r) of the
    # orbit, 69.4 minutes of a sidereal day; the penumbra adds a minute at
    # each end.
    period_min = 86164.1 / 60.0
    angles = np.linspace(0.0, 2 * math.pi, 200_001)
    light = np.array(
        [earth_shadow((GEO_KM * math.cos(a), GEO_KM * math.sin(a), 0.0)) for a in angles[::20]]
    )
    share = period_min / light.size
    mostly_dark = share * np.count_nonzero(light < 0.5)
    any_shadow = share * np.count_nonzero(light < 1.0)
    assert mostly_dark == pytest.approx(69.4, abs=0.3)
    assert 70.5 < any_shadow < 72.5


# --- Solar radiation pressure -------------------------------------------------------------


def test_radiation_pressure_size_and_direction() -> None:
    assert pytest.approx(4.54e-6, rel=1e-3) == SOLAR_PRESSURE_1AU_NM2
    srp = SolarRadiationPressure(SUN_MODEL.sun_components, area_to_mass_m2kg=0.01)
    assert srp.acceleration_1au_ms2 == pytest.approx(5.90e-8, rel=1e-3)
    x = np.array([0.4, -0.3, 0.1, 0.0, 0.0, 0.0])
    t = 1.7
    acc = np.array(srp.acceleration(t, x))
    away = x[:3] - np.array(SUN_MODEL.sun_components(t))
    # Away from the Sun, at the inverse square of the distance.
    np.testing.assert_allclose(acc / np.linalg.norm(acc), away / np.linalg.norm(away), rtol=1e-13)
    distance_au = np.linalg.norm(away) * LU / AU_KM
    size_ms2 = np.linalg.norm(acc) * EARTH_MOON.AU_kms2 * 1e3
    assert size_ms2 == pytest.approx(srp.acceleration_1au_ms2 / distance_au**2, rel=1e-12)
    assert srp.sunlight(t, x) == 1.0
    # A mirror is pushed twice as hard as a black surface.
    black = SolarRadiationPressure(SUN_MODEL.sun_components, 0.01, reflectivity=1.0)
    mirror = SolarRadiationPressure(SUN_MODEL.sun_components, 0.01, reflectivity=2.0)
    np.testing.assert_allclose(
        np.array(mirror.acceleration(t, x)), 2.0 * np.array(black.acceleration(t, x)), rtol=1e-13
    )
    with pytest.raises(ValueError, match="reflectivity"):
        SolarRadiationPressure(SUN_MODEL.sun_components, 0.01, reflectivity=3.0)
    with pytest.raises(ValueError, match="area_to_mass"):
        SolarRadiationPressure(SUN_MODEL.sun_components, -1.0)


def test_radiation_pressure_stops_in_the_moons_shadow() -> None:
    # The four-body model's frame: the Moon at 1 - mu on the x-axis, and the
    # Sun on +x at t = 0 (a new moon), so the Moon's shadow points back along
    # -x toward the Earth.
    sun = BCR4BP.from_system(sun_phase_deg=0.0)
    moon = Shadow(MOON.radius_km / LU, lambda t: (1.0 - MU, 0.0, 0.0))
    srp = SolarRadiationPressure(sun.sun_components, 0.01, shadows=[moon])
    behind = [1.0 - MU - 10_000.0 / LU, 0.0, 0.0, 0, 0, 0]
    beside = [1.0 - MU - 10_000.0 / LU, 3_000.0 / LU, 0.0, 0, 0, 0]
    assert srp.sunlight(0.0, behind) == 0.0
    assert np.linalg.norm(srp.acceleration(0.0, behind)) == 0.0
    assert srp.sunlight(0.0, beside) == 1.0
    # Half a synodic month later the Sun is on the other side and the same
    # point is lit.
    assert srp.sunlight(0.5 * sun.sun_period, behind) == 1.0


# --- A perturbed model is still one model -------------------------------------------------


def perturbed_halo_model() -> Perturbed:
    moon = Shadow(MOON.radius_km / LU, lambda t: (1.0 - MU, 0.0, 0.0), min_width=200.0 / LU)
    earth = Shadow(EARTH.radius_km / LU, lambda t: (-MU, 0.0, 0.0))
    srp = SolarRadiationPressure(SUN_MODEL.sun_components, 0.05, shadows=[earth, moon])
    lumpy = GravityHarmonics.oblate(
        MU, MOON.radius_km / LU, MOON.j2, position=lambda t: (1.0 - MU, 0.0, 0.0)
    )
    return Perturbed(SUN_MODEL, [srp, lumpy])


def test_no_terms_is_the_base_model_and_attributes_pass_through() -> None:
    base = CR3BP(MU)
    same = Perturbed(base, [])
    np.testing.assert_array_equal(same.rhs(0.3, HALO.x0), base.rhs(0.3, HALO.x0))
    np.testing.assert_array_equal(same.jacobian(0.3, HALO.x0), base.jacobian(0.3, HALO.x0))
    assert same.jacobi_constant(HALO.x0) == base.jacobi_constant(HALO.x0)
    assert same.state_dim == 6 and same.mu == MU
    with pytest.raises(AttributeError):
        same.no_such_thing  # noqa: B018
    with pytest.raises(ValueError, match="position and velocity"):
        Perturbed(TwoBodyPlanar(), [])


class TwoBodyPlanar:
    state_dim = 4


def test_jacobian_and_symbolic_equations_of_a_perturbed_model() -> None:
    model = perturbed_halo_model()
    t_sym, x_sym = ca.SX.sym("t"), ca.SX.sym("x", 6)
    rate = ca.vertcat(*model.equations(t_sym, [x_sym[i] for i in range(6)]))
    symbolic = ca.Function("f", [t_sym, x_sym], [rate, ca.jacobian(rate, x_sym)])
    rng = np.random.default_rng(11)
    # Points near the Moon, some of them inside its penumbra at t = 2.
    sun = np.array(SUN_MODEL.sun_components(2.0))
    down_sun = -sun / np.linalg.norm(sun)
    points = [HALO.x0]
    for _ in range(10):
        along = rng.uniform(3000.0, 30_000.0) / LU
        across = np.cross(down_sun, [0, 0, 1.0]) * rng.uniform(1500.0, 2100.0) / LU
        r = np.array([1.0 - MU, 0, 0]) + along * down_sun + across
        points.append(np.concatenate([r, rng.uniform(-0.5, 0.5, 3)]))
    partly = 0
    for x in points:
        light = float(model.terms[0].sunlight(2.0, x))
        partly += 0.0 < light < 1.0
        value, jac = (np.array(v) for v in symbolic(2.0, x))
        np.testing.assert_allclose(value.ravel(), model.rhs(2.0, x), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(jac, model.jacobian(2.0, x), rtol=1e-9, atol=1e-9)
        h = 1e-7
        central = np.column_stack(
            [(model.rhs(2.0, x + h * e) - model.rhs(2.0, x - h * e)) / (2 * h) for e in np.eye(6)]
        )
        np.testing.assert_allclose(model.jacobian(2.0, x), central, rtol=2e-5, atol=2e-5)
    assert partly >= 2  # the penumbra was sampled


def test_the_terms_change_a_halo_revolution_by_what_they_should() -> None:
    # Sunlight on 0.05 m^2/kg is 3e-7 m/s^2: over a 6.4-day revolution that is
    # tens of km. The Moon's oblateness is felt only at perilune.
    base_end = propagate(SUN_MODEL, HALO.x0, (0.0, HALO.period)).x[-1]
    srp = SolarRadiationPressure(SUN_MODEL.sun_components, 0.05)
    lit_end = propagate(Perturbed(SUN_MODEL, [srp]), HALO.x0, (0.0, HALO.period)).x[-1]
    moved_km = np.linalg.norm(lit_end[:3] - base_end[:3]) * LU
    assert 5.0 < moved_km < 500.0
    lumpy = GravityHarmonics.oblate(
        MU, MOON.radius_km / LU, MOON.j2, position=lambda t: (1.0 - MU, 0.0, 0.0)
    )
    lumpy_end = propagate(Perturbed(SUN_MODEL, [lumpy]), HALO.x0, (0.0, HALO.period)).x[-1]
    assert 1e-3 < np.linalg.norm(lumpy_end[:3] - base_end[:3]) * LU < 50.0


def test_collocation_integrates_a_perturbed_model() -> None:
    # One model for the propagator and the optimizer, shadow included: a
    # quarter of a halo period with thrust locked off.
    model = perturbed_halo_model()
    tf = HALO.period / 4.0
    truth = propagate(model, HALO.x0, (0.0, tf)).x[-1]
    errors = []
    for intervals in (20, 40):
        problem = Problem(
            model=AccelerationControl(model),
            x0=HALO.x0,
            cost=Cost.CONTROL_ENERGY,
            control_lower=np.zeros(3),
            control_upper=np.zeros(3),
            tf_bounds=(tf, tf),
        )
        t = np.linspace(0.0, tf, intervals + 1)
        start = propagate(model, HALO.x0, (0.0, tf), t_eval=t)
        sol = solve_on_mesh(
            problem, Guess(t, start.x, np.zeros((t.size, 3))), mesh=intervals, tol=1e-12
        )
        assert sol.success, sol.status
        errors.append(float(np.abs(sol.x[-1] - truth).max()))
    assert errors[1] < 1e-6
    assert 12.0 < errors[0] / errors[1] < 20.0
    # And a vehicle that carries its mass wraps it like any other model.
    heavy = ThrustWithMass(model, 3.0)
    rate = heavy.rhs(0.0, np.append(HALO.x0, 1.0), np.zeros(3))
    np.testing.assert_allclose(rate[:6], model.rhs(0.0, HALO.x0), rtol=1e-14)


# --- Gravity harmonics --------------------------------------------------------------------


def test_oblateness_matches_the_j2_model() -> None:
    j2 = J2.for_body(EARTH)
    term = GravityHarmonics.oblate(1.0, 1.0, EARTH.j2)
    point_mass = TwoBody(1.0)
    rng = np.random.default_rng(2)
    for _ in range(20):
        x = np.concatenate([rng.uniform(-3.0, 3.0, 3), np.zeros(3)])
        if np.linalg.norm(x[:3]) < 1.0:
            continue
        expected = j2.rhs(0.0, x)[3:] - point_mass.rhs(0.0, x)[3:]
        np.testing.assert_allclose(term.acceleration(0.0, x), expected, rtol=1e-11, atol=1e-18)


@pytest.mark.parametrize("degree", [2, 4, 8])
def test_acceleration_is_the_gradient_of_the_potential(degree: int) -> None:
    # Random coefficients to the given degree, every order. The potential is
    # written with Legendre functions and angles, the acceleration with
    # Cunningham's recursion: two routes to the same field.
    rng = np.random.default_rng(degree)
    c = np.tril(rng.normal(size=(degree + 1, degree + 1))) * 1e-3
    s = np.tril(rng.normal(size=(degree + 1, degree + 1))) * 1e-3
    s[:, 0] = 0.0
    term = GravityHarmonics(1.0, 1.0, c, s)
    h = 1e-6
    for _ in range(8):
        r = rng.uniform(-2.5, 2.5, 3)
        if np.linalg.norm(r) < 1.2:
            continue
        gradient = [
            (term.potential(*(r + h * e)) - term.potential(*(r - h * e))) / (2 * h)
            for e in np.eye(3)
        ]
        np.testing.assert_allclose(term.body_acceleration(*r), gradient, rtol=2e-6, atol=1e-10)


def test_tesseral_terms_turn_with_the_body() -> None:
    # A field with only C22, and the body turned by 30 degrees about its pole:
    # the pull at a point is the unturned pull at the point turned back.
    c = np.zeros((3, 3))
    c[2, 2] = 2.2e-5
    angle = math.radians(30.0)
    cs, sn = math.cos(angle), math.sin(angle)

    def turned(t):
        return (cs, sn, 0.0), (-sn, cs, 0.0), (0.0, 0.0, 1.0)

    still = GravityHarmonics(1.0, 1.0, c, np.zeros((3, 3)))
    moving = GravityHarmonics(1.0, 1.0, c, np.zeros((3, 3)), axes=turned)
    rotation = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    r = np.array([1.4, 0.3, 0.5])
    expected = rotation @ np.array(still.acceleration(0.0, [*(rotation.T @ r), 0, 0, 0]))
    np.testing.assert_allclose(moving.acceleration(0.0, [*r, 0, 0, 0]), expected, rtol=1e-13)
    # C22 pulls differently along the body's long and short equatorial axes.
    along = still.acceleration(0.0, [2.0, 0, 0, 0, 0, 0])[0]
    across = still.acceleration(0.0, [0, 2.0, 0, 0, 0, 0])[1]
    assert along < 0.0 < across


def test_normalization_factors() -> None:
    c_bar = np.zeros((3, 3))
    c_bar[2, 0] = c_bar[2, 1] = c_bar[2, 2] = 1.0
    c, s = unnormalized(c_bar, c_bar)
    assert c[2, 0] == pytest.approx(math.sqrt(5.0), rel=1e-15)
    assert c[2, 1] == pytest.approx(math.sqrt(5.0 / 3.0), rel=1e-15)
    assert c[2, 2] == pytest.approx(math.sqrt(5.0 / 12.0), rel=1e-15)
    np.testing.assert_array_equal(c, s)
    # The Earth's normalized C20 is -4.8417e-4; unnormalized it is -J2.
    earth = np.zeros((3, 3))
    earth[2, 0] = -4.84165e-4
    assert unnormalized(earth, np.zeros((3, 3)))[0][2, 0] == pytest.approx(-EARTH.j2, rel=1e-4)
    with pytest.raises(ValueError, match="square"):
        unnormalized(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="square"):
        GravityHarmonics(1.0, 1.0, np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="positive"):
        GravityHarmonics(0.0, 1.0, np.zeros((3, 3)), np.zeros((3, 3)))


def test_harmonics_of_a_moving_body_in_an_n_body_model() -> None:
    # The Moon's oblateness in an Earth-centered model, with the Moon on a track.
    moon_track = CircularTrack(1.0, 1.0)
    base = EphemerisModel(
        center=PointMass("EARTH", 1.0 - MU), others=(PointMass("MOON", MU, moon_track),)
    )
    lumpy = GravityHarmonics.oblate(MU, MOON.radius_km / LU, MOON.j2, position=moon_track.position)
    model = Perturbed(base, [lumpy])
    t = 0.9
    moon = np.array(moon_track.position(t))
    x = np.concatenate([moon + np.array([0.0, 0.0, 3000.0 / LU]), [0.1, 0.2, 0.0]])
    extra = model.rhs(t, x)[3:] - base.rhs(t, x)[3:]
    # Over the pole J2 weakens the pull: an outward push of 3 J2 GM R^2 / r^4...
    r = 3000.0 / LU
    expected = 3.0 * MOON.j2 * MU * (MOON.radius_km / LU) ** 2 / r**4
    np.testing.assert_allclose(extra, [0.0, 0.0, expected], rtol=1e-10, atol=1e-16)
    h = 1e-7
    central = np.column_stack(
        [(model.rhs(t, x + h * e) - model.rhs(t, x - h * e)) / (2 * h) for e in np.eye(6)]
    )
    analytic = model.jacobian(t, x)
    np.testing.assert_allclose(analytic, central, rtol=1e-6, atol=1e-8 * np.abs(analytic).max())
    assert model.body("MOON").gm == MU  # the base model's methods pass through
