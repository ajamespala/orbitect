"""The Moon's gravity field from GRAIL, and fields read from files."""

import hashlib
import math

import casadi as ca
import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.models.ephemeris import CircularTrack, EphemerisModel, PointMass
from orbitect.models.gravity_field import (
    FIELDS,
    FieldHarmonics,
    GravityField,
    fetch_field,
    fetch_to_cache,
    lunar_field,
    read_shadr,
)
from orbitect.models.lunar_orientation import LUNAR_KERNELS, AxesTrack, locked_axes
from orbitect.models.perturbations import GravityHarmonics, Perturbed, unnormalized
from orbitect.models.two_body import TwoBody
from orbitect.propagate.propagator import propagate

LU, TU = EARTH_MOON.LU_km, EARTH_MOON.TU_s
UNIT_GM = LU**3 / TU**2


def normalized_potential(field: GravityField, r_km: np.ndarray) -> float:
    """The field's potential beyond the point mass, the textbook way, in km^2/s^2.

    Fully normalized associated Legendre functions by the standard column
    recursion in latitude, and sines and cosines of longitude: nothing in
    common with the recursion under test.
    """
    x, y, z = r_km
    r = math.sqrt(x * x + y * y + z * z)
    sin_lat, cos_lat = z / r, math.hypot(x, y) / r
    lon = math.atan2(y, x)
    N = field.degree
    P = np.zeros((N + 1, N + 1))
    P[0, 0] = 1.0
    for m in range(1, N + 1):
        factor = math.sqrt(3.0) if m == 1 else math.sqrt((2 * m + 1) / (2 * m))
        P[m, m] = factor * cos_lat * P[m - 1, m - 1]
    for m in range(N):
        P[m + 1, m] = math.sqrt(2 * m + 3) * sin_lat * P[m, m]
        for n in range(m + 2, N + 1):
            a = math.sqrt((4 * n * n - 1) / (n * n - m * m))
            b = math.sqrt(((n - 1) ** 2 - m * m) / (4 * (n - 1) ** 2 - 1))
            P[n, m] = a * (sin_lat * P[n - 1, m] - b * P[n - 2, m])
    total = 0.0
    for n in range(1, N + 1):
        scale = (field.radius_km / r) ** n
        for m in range(n + 1):
            wave = field.c[n, m] * math.cos(m * lon) + field.s[n, m] * math.sin(m * lon)
            total += scale * P[n, m] * wave
    return field.gm_km3s2 / r * total


# --- The shipped field ---------------------------------------------------------------------


def test_shipped_field_is_grgm1200a_to_degree_100_with_its_provenance() -> None:
    field = lunar_field()
    assert field.name == "GRGM1200A" and field.degree == 100
    assert field.c.shape == (101, 101)
    # The product's header line.
    assert field.radius_km == 1738.0
    assert field.gm_km3s2 == 4902.8001224453001
    assert field.provenance["gm_label_km3s2"] == 4902.80011526323
    assert field.provenance["source_sha256"] == FIELDS["GRGM1200A"]["sha256"]
    assert field.provenance["source_url"] == FIELDS["GRGM1200A"]["url"]
    assert "doi:10.1002/2014GL060027" in field.provenance["citation"]
    assert "DE430" in field.provenance["frame"]
    # Values as printed in the product, to every digit.
    assert field.c[2, 0] == -9.0884339347424299e-05
    assert field.c[2, 2] == 3.46730964706963e-05
    assert field.c[0, 0] == 1.0 and field.c[1, 0] == 0.0 and field.c[1, 1] == 0.0
    assert np.all(np.triu(field.c, 1) == 0.0) and np.all(field.s[:, 0] == 0.0)


def test_low_degree_values_are_the_moons() -> None:
    field = lunar_field()
    # J2 = 2.0322e-4 and C22 = 2.2381e-5, the Moon's known oblateness and its
    # elongation toward the Earth; C22 is a ninth of J2, where the Earth's is
    # a six-hundredth.
    assert field.j2 == pytest.approx(2.0322e-4, rel=1e-4)
    assert field.c22 == pytest.approx(2.2381e-5, rel=1e-4)
    assert 8.0 < field.j2 / field.c22 < 10.0
    # Principal axes: the products of inertia vanish, so these are tiny.
    assert abs(field.c[2, 1]) < 1e-8 and abs(field.s[2, 1]) < 1e-8 and abs(field.s[2, 2]) < 1e-8
    # The spectrum falls as Kaula's rule says, within a factor of a few.
    for n in (20, 50, 100):
        power = math.sqrt(np.sum(field.c[n] ** 2 + field.s[n] ** 2) / (2 * n + 1))
        assert 0.2 < power / (3.6e-4 / n**2) < 5.0
    summary = field.summary()
    assert summary["degree"] == 100 and summary["radius_km"] == 1738.0
    assert summary["j2"] == field.j2
    assert summary["resolved_altitude_km"] == pytest.approx(54.6, abs=0.1)
    assert field.resolved_altitude_km(55) == pytest.approx(99.3, abs=0.1)


def test_degree_is_a_setting() -> None:
    small = lunar_field(8)
    assert small.degree == 8 and small.c.shape == (9, 9)
    np.testing.assert_array_equal(small.c, lunar_field().c[:9, :9])
    assert lunar_field().truncated(8).provenance == small.provenance
    for bad in (1, 101):
        with pytest.raises(ValueError, match="between 2 and 100"):
            lunar_field(bad)
    with pytest.raises(ValueError, match="between 0 and 8"):
        small.truncated(9)
    with pytest.raises(ValueError, match="square"):
        GravityField("x", 1.0, 1.0, np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="positive"):
        GravityField("x", 0.0, 1.0, np.zeros((3, 3)), np.zeros((3, 3)))


# --- The acceleration ----------------------------------------------------------------------


@pytest.mark.parametrize("degree", [2, 30, 60])
def test_normalized_recursion_matches_the_plain_one(degree: int) -> None:
    # Two recursions for the same field: the plain one on unnormalized
    # numbers, which is fine at low degree, and the normalized one.
    field = lunar_field(degree)
    c, s = unnormalized(field.c, field.s)
    plain = GravityHarmonics(1.0, 1.0, c, s)
    normalized = FieldHarmonics(1.0, 1.0, field.c, field.s)
    rng = np.random.default_rng(degree)
    for _ in range(6):
        r = rng.normal(size=3)
        r *= rng.uniform(1.03, 1.5) / np.linalg.norm(r)
        np.testing.assert_allclose(
            normalized.body_acceleration(*r), plain.body_acceleration(*r), rtol=1e-9, atol=1e-16
        )


@pytest.mark.parametrize("degree", [10, 100])
def test_acceleration_is_the_gradient_of_the_textbook_potential(degree: int) -> None:
    # At 100 km and at 50 km altitude, in km and s. The potential is written
    # with normalized Legendre functions and angles; its finite-difference
    # gradient is the acceleration to 1e-6 of the field's own size.
    field = lunar_field(degree)
    term = FieldHarmonics(field.gm_km3s2, field.radius_km, field.c, field.s)
    rng = np.random.default_rng(degree)
    h = 1e-3
    for altitude in (100.0, 50.0):
        r = rng.normal(size=3)
        r *= (field.radius_km + altitude) / np.linalg.norm(r)
        gradient = np.array(
            [
                (normalized_potential(field, r + h * e) - normalized_potential(field, r - h * e))
                / (2 * h)
                for e in np.eye(3)
            ]
        )
        got = np.array(term.body_acceleration(*r))
        assert np.linalg.norm(got - gradient) < 2e-6 * np.linalg.norm(got)


def test_the_term_in_a_model_and_its_derivatives() -> None:
    # The field on a Moon-centered two-body model, in the package's units,
    # with the body turned by fixed axes. Jacobian by automatic differentiation
    # against finite differences; compiled and plain evaluation agree.
    field = lunar_field(20)
    gm = field.gm_km3s2 / UNIT_GM
    angle = 0.7
    cs, sn = math.cos(angle), math.sin(angle)

    def axes(t):
        return (cs, sn, 0.0), (-sn, cs, 0.0), (0.0, 0.0, 1.0)

    term = field.term(axes=axes)
    assert isinstance(term, FieldHarmonics) and term.max_degree == 20
    assert term.radius == pytest.approx(1738.0 / LU) and term.gm == pytest.approx(gm)
    plain = Perturbed(TwoBody(gm), [term])
    fast = Perturbed(TwoBody(gm), [term], compiled=True)
    r = 1838.0 / LU
    x = np.array([0.3 * r, -0.5 * r, 0.81 * r, 0.4, 0.2, -0.1])
    np.testing.assert_allclose(fast.rhs(0.0, x), plain.rhs(0.0, x), rtol=1e-12)
    h = 1e-9
    central = np.column_stack(
        [(fast.rhs(0.0, x + h * e) - fast.rhs(0.0, x - h * e)) / (2 * h) for e in np.eye(6)]
    )
    analytic = fast.jacobian(0.0, x)
    np.testing.assert_allclose(analytic, central, rtol=1e-5, atol=1e-7 * np.abs(analytic).max())
    # On symbols it is the same function.
    t_sym, x_sym = ca.SX.sym("t"), ca.SX.sym("x", 6)
    rate = ca.vertcat(*plain.equations(t_sym, [x_sym[i] for i in range(6)]))
    value = np.array(ca.Function("f", [t_sym, x_sym], [rate])(0.0, x)).ravel()
    np.testing.assert_allclose(value, plain.rhs(0.0, x), rtol=1e-12)
    # A lower degree is a setting of the term too.
    assert field.term(degree=4).max_degree == 4


def test_what_the_field_does_to_a_low_polar_orbit() -> None:
    # 100 km circular polar orbit, one day, with a point-mass Moon and with
    # the field to degree 20. A point mass keeps the altitude to a metre; the
    # field's lumps move it by more than a kilometre within a day.
    field = lunar_field(20)
    gm = field.gm_km3s2 / UNIT_GM
    r = (field.radius_km + 100.0) / LU
    x0 = np.array([r, 0.0, 0.0, 0.0, 0.0, math.sqrt(gm / r)])
    day = 86400.0 / TU
    alone = propagate(TwoBody(gm), x0, (0.0, day), rtol=1e-11, atol=1e-13)
    lumpy = propagate(
        Perturbed(TwoBody(gm), [field.term()], compiled=True),
        x0,
        (0.0, day),
        rtol=1e-11,
        atol=1e-13,
    )
    altitude_alone = np.linalg.norm(alone.x[:, :3], axis=1) * LU - field.radius_km
    altitude_lumpy = np.linalg.norm(lumpy.x[:, :3], axis=1) * LU - field.radius_km
    assert np.ptp(altitude_alone) < 1e-3
    assert 1.0 < np.ptp(altitude_lumpy) < 30.0
    assert altitude_lumpy.min() > 80.0


# --- Files and downloads ---------------------------------------------------------------------


def write_shadr(path, degree: int = 3, flag: int = 1) -> None:
    lines = [
        " 1.7380000000000000e+03, 4.9028001224453001e+03, 6.4e-15, "
        f"{degree}, {degree}, {flag}, 0.0, 0.0"
    ]
    field = lunar_field(max(degree, 2))
    for n in range(1, degree + 1):
        for m in range(n + 1):
            lines.append(f"{n:5d},{m:5d},{field.c[n, m]:23.16e},{field.s[n, m]:23.16e}, 0.0, 0.0")
    path.write_text("\n".join(lines) + "\n")


def test_reading_a_pds_table(tmp_path) -> None:
    file = tmp_path / "small_sha.tab"
    write_shadr(file, 6)
    field = read_shadr(file)
    assert field.name == "small_sha" and field.degree == 6
    assert field.radius_km == 1738.0 and field.gm_km3s2 == 4902.8001224453001
    np.testing.assert_array_equal(field.c, lunar_field(6).c)
    np.testing.assert_array_equal(field.s, lunar_field(6).s)
    assert read_shadr(file, degree=4).degree == 4
    with pytest.raises(ValueError, match="less than"):
        read_shadr(file, degree=9)
    write_shadr(file, 3, flag=0)
    with pytest.raises(ValueError, match="fully normalized"):
        read_shadr(file)


def test_cache_checks_what_is_there_and_refuses_what_it_should(tmp_path) -> None:
    # A file already in the cache with the right checksum is returned without
    # a connection.
    name = "gggrx_1200a_sha.tab"
    body = b"stand-in"
    (tmp_path / name).write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    url = FIELDS["GRGM1200A"]["url"]
    assert fetch_to_cache(url, digest, cache=tmp_path) == tmp_path / name
    with pytest.raises(OSError, match="https"):
        fetch_to_cache("http://example.invalid/x.tab", digest, cache=tmp_path)
    with pytest.raises(KeyError, match="unknown field"):
        fetch_field("NO_SUCH_FIELD")
    assert set(LUNAR_KERNELS) == {"orientation", "frames"}
    assert all(len(entry["sha256"]) == 64 for entry in LUNAR_KERNELS.values())


# --- Orientation without a kernel ------------------------------------------------------------


def test_locked_axes_face_the_earth_and_evaluate_on_symbols() -> None:
    mu = EARTH_MOON.mu
    model = EphemerisModel(
        center=PointMass("MOON", mu),
        others=(PointMass("EARTH", 1.0 - mu, CircularTrack(1.0, 1.0)),),
    )
    axes = locked_axes(model, 0.0, 6.0)
    assert isinstance(axes, AxesTrack) and axes.fit_error < 1e-12
    for t in (0.1, 2.3, 5.9):
        rotation = axes.matrix(t)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        toward_earth = model.body_state("EARTH", t)[:3]
        np.testing.assert_allclose(
            rotation[0], toward_earth / np.linalg.norm(toward_earth), atol=1e-12
        )
        np.testing.assert_allclose(rotation[2], [0.0, 0.0, 1.0], atol=1e-12)
    t = ca.SX.sym("t")
    rows = axes(t)
    flat = ca.vertcat(*[component for row in rows for component in row])
    value = np.array(ca.Function("a", [t], [flat])(2.3)).reshape(3, 3)
    np.testing.assert_allclose(value, axes.matrix(2.3), atol=1e-13)
    with pytest.raises(ValueError, match="three axes"):
        AxesTrack(axes.rows[:2])


# --- With the kernels: needs the network once, and the ephemeris extra ----------------------


@pytest.fixture(scope="module")
def dated():
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    from orbitect.core.time import Epoch
    from orbitect.models.lunar_orientation import fetch_lunar_kernels, lunar_axes

    updates: list[ProgressUpdate] = []
    kernels = fetch_lunar_kernels(progress=updates.append)
    model = EphemerisModel.from_spice(
        Epoch.from_utc("2026-12-01T00:00:00"), 30.0, center="MOON", segment_days=1.0
    )
    return model, lunar_axes(model, 30.0, kernels=kernels), kernels


@pytest.mark.network
def test_true_orientation_is_fitted_to_a_microarcsecond_and_librates(dated) -> None:
    model, axes, kernels = dated
    assert axes.fit_error * 206265.0 < 1e-3  # arcseconds
    import spiceypy

    from orbitect.models.ephemeris import _load

    locked = locked_axes(model, 0.0, 29.0 * 86400.0 / TU, segment=86400.0 / TU)
    worst = 0.0
    for day in np.linspace(0.0, 29.0, 30):
        t = day * 86400.0 / TU
        rotation = axes.matrix(t)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
        gap = rotation @ locked.matrix(t).T
        worst = max(worst, math.degrees(math.acos(min(1.0, (np.trace(gap) - 1.0) / 2.0))))
    # The stand-in that ignores librations is off by several degrees, as the
    # docs say: up to 10.
    assert 5.0 < worst < 11.0
    # The frame the maps use is a fixed 104 arcseconds from the principal axes.
    import naif_de440
    import naif_leapseconds

    _load([naif_leapseconds.leapseconds, naif_de440.de440, *kernels])
    fixed = np.asarray(spiceypy.pxform("MOON_PA_DE440", "MOON_ME_DE440_ME421", 0.0))
    arcsec = math.degrees(math.acos((np.trace(fixed) - 1.0) / 2.0)) * 3600.0
    assert arcsec == pytest.approx(104.0, abs=1.0)


@pytest.mark.network
@pytest.mark.slow
def test_a_100_km_polar_orbit_in_the_real_field(dated) -> None:
    # Fourteen days in DE440 about the Moon, with the Earth and the Sun. With
    # point masses the lowest altitude stays at 99.9 km. With the field to
    # degree 50 on the Moon's true axes it has been down to 88 km.
    model, axes, _ = dated
    field = lunar_field(50)
    rotation = axes.matrix(0.0)
    r = (field.radius_km + 100.0) / LU
    speed = math.sqrt(model.center.gm / r)
    x0 = np.concatenate([rotation.T @ [r, 0.0, 0.0], rotation.T @ [0.0, 0.0, speed]])
    span = (0.0, 14.0 * 86400.0 / TU)
    lumpy = Perturbed(model, [field.term(axes=axes)], compiled=True)

    def lowest(flown) -> float:
        return float((np.linalg.norm(flown.x[:, :3], axis=1) * LU - field.radius_km).min())

    alone = lowest(propagate(model, x0, span, rtol=1e-10, atol=1e-12))
    real = lowest(propagate(lumpy, x0, span, rtol=1e-10, atol=1e-12))
    assert alone == pytest.approx(99.9, abs=0.2)
    assert real == pytest.approx(87.8, abs=1.5)


# --- The offline orientation: the IAU rotation model ----------------------------------------


def test_iau_axes_are_a_rotation_and_evaluate_on_symbols() -> None:
    from orbitect.core.time import Epoch
    from orbitect.models.lunar_orientation import IAU_AXES_MAX_DEGREE, IauLunarAxes

    axes = IauLunarAxes(Epoch.from_utc("2026-12-01T00:00:00"))
    assert axes.max_degree == IAU_AXES_MAX_DEGREE == 500
    for t in (0.0, 3.3, 80.0):
        rotation = axes.matrix(t)
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-14)
    # The Moon turns once a sidereal month, 27.32 days, about its pole.
    month = 27.321661 * 86400.0 / TU
    a, b = axes.matrix(0.0), axes.matrix(month)
    turned = math.degrees(math.acos(min(1.0, (np.trace(a @ b.T) - 1.0) / 2.0)))
    assert turned < 0.3
    # Its pole is 1.54 degrees from the pole of the ecliptic.
    obliquity = math.radians(23.4392911)
    ecliptic_pole = np.array([0.0, -math.sin(obliquity), math.cos(obliquity)])
    assert math.degrees(math.acos(a[2] @ ecliptic_pole)) == pytest.approx(1.54, abs=0.05)
    t = ca.SX.sym("t")
    flat = ca.vertcat(*[component for row in axes(t) for component in row])
    value = np.array(ca.Function("a", [t], [flat])(3.3)).reshape(3, 3)
    np.testing.assert_allclose(value, axes.matrix(3.3), atol=1e-13)


def test_lunar_gravity_falls_back_with_a_warning_and_refuses_too_high_a_degree() -> None:
    from orbitect.core.time import Epoch
    from orbitect.models.lunar_orientation import IauLunarAxes, lunar_gravity

    mu = EARTH_MOON.mu
    epoch = Epoch.from_utc("2026-12-01T00:00:00")
    moon_track = CircularTrack(1.0, 1.0)
    model = EphemerisModel(
        center=PointMass("EARTH", 1.0 - mu),
        others=(PointMass("MOON", mu, moon_track),),
        epoch=epoch,
    )
    term = lunar_gravity(model, 5.0, degree=8, orientation="iau")
    assert term.max_degree == 8 and isinstance(term.axes, IauLunarAxes)
    assert term.position == moon_track.position
    # Asked for the kernel where it cannot be had, it says why and falls back.
    with pytest.warns(UserWarning, match="falling back to the IAU rotation model"):
        fallen = lunar_gravity(model, 5.0, degree=8, kernels=["/no/such/kernel.bpc"])
    assert isinstance(fallen.axes, IauLunarAxes)
    with pytest.raises((ImportError, OSError)):
        lunar_gravity(model, 5.0, degree=8, orientation="kernel", kernels=["/no/such/kernel.bpc"])
    # The IAU model's 100 m is too coarse for the finest fields.
    big = GravityField("big", 4902.8, 1738.0, np.zeros((602, 602)), np.zeros((602, 602)))
    with pytest.raises(ValueError, match="up to degree 500"):
        lunar_gravity(model, 5.0, degree=600, field=big, orientation="iau")
    with pytest.raises(ValueError, match="orientation must be"):
        lunar_gravity(model, 5.0, orientation="guess")
    undated = EphemerisModel(center=PointMass("MOON", mu), others=())
    with pytest.raises(ValueError, match="tied to a date"):
        lunar_gravity(undated, 5.0)
    # With the Moon at the center the field sits at the origin.
    centered = EphemerisModel(center=PointMass("MOON", mu), others=(), epoch=epoch)
    assert lunar_gravity(centered, 5.0, orientation="iau").position is None


@pytest.mark.network
def test_iau_model_is_within_twelve_arcseconds_of_the_kernel(dated) -> None:
    # Every day of a month here; over the year from this date the worst is
    # 11.8 arcseconds, 100 m at the surface.
    from orbitect.models.lunar_orientation import IauLunarAxes

    model, axes, _ = dated
    iau = IauLunarAxes(model.epoch)
    worst = 0.0
    for day in np.linspace(0.0, 30.0, 31):
        t = day * 86400.0 / TU
        gap = axes.matrix(t) @ iau.matrix(t).T
        worst = max(worst, math.degrees(math.acos(min(1.0, (np.trace(gap) - 1.0) / 2.0))))
    assert worst * 3600.0 < 13.0
    assert worst * 3600.0 > 1.0  # and it is not the kernel itself
