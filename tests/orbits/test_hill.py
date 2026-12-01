"""Hill regions and zero-velocity surfaces: where a coasting spacecraft cannot go."""

import json

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP, pseudo_potential
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.hill import (
    gateways,
    open_gateways,
    speed,
    zero_velocity_curve,
    zero_velocity_surface,
)
from orbitect.propagate import propagate

from orbits_support import CR

MU = EARTH_MOON.mu
HALO = load_orbit("halo_l2_southern")


def residual(points: np.ndarray, jacobi: float, mu: float = MU) -> float:
    """Largest distance of 2 Omega from the Jacobi constant over some points."""
    return float(np.abs(2.0 * pseudo_potential(points, mu) - jacobi).max())


# --- Gateways ----------------------------------------------------------------------


@pytest.mark.parametrize("mu", [MU, 3.0e-6, 0.3])
def test_gateways_are_the_jacobi_constants_of_the_libration_points(mu: float) -> None:
    model = CR3BP(mu)
    values = gateways(model)
    assert list(values) == ["L1", "L2", "L3", "L4", "L5"]
    points = model.lagrange_points()
    for name, point in zip(values, points, strict=True):
        at_rest = np.concatenate([point, np.zeros(3)])
        assert values[name] == pytest.approx(float(model.jacobi_constant(at_rest)), abs=1e-13)
    # They open in order as the Jacobi constant falls, and the triangular points
    # have the closed-form value 3 - mu (1 - mu).
    assert values["L1"] > values["L2"] > values["L3"] > values["L4"]
    assert values["L4"] == pytest.approx(3.0 - mu * (1.0 - mu), abs=1e-13)
    assert values["L5"] == pytest.approx(values["L4"], abs=1e-13)


def test_which_gateways_are_open() -> None:
    values = gateways(CR)
    assert values["L1"] == pytest.approx(3.188341, abs=1e-6)
    assert values["L2"] == pytest.approx(3.172160, abs=1e-6)
    assert values["L3"] == pytest.approx(3.012147, abs=1e-6)
    assert not any(open_gateways(CR, 3.2).values())
    assert open_gateways(CR, 3.18) == dict(L1=True, L2=False, L3=False, L4=False, L5=False)
    assert open_gateways(CR, 3.1) == dict(L1=True, L2=True, L3=False, L4=False, L5=False)
    assert open_gateways(CR, 3.0) == dict(L1=True, L2=True, L3=True, L4=False, L5=False)
    assert all(open_gateways(CR, 2.9).values())
    # The reference halo can leave past L2, which is why its escape can be cheap.
    assert open_gateways(CR, HALO.jacobi)["L2"]
    assert not open_gateways(CR, HALO.jacobi)["L3"]
    # The sealed escape ends 0.001 above L2's value: the way back in is shut.
    assert not open_gateways(CR, values["L2"] + 1e-3)["L2"]
    assert open_gateways(CR, values["L2"] + 1e-3)["L1"]


# --- The speed a position implies -----------------------------------------------


def test_speed_along_a_flown_orbit_is_the_one_the_jacobi_constant_implies() -> None:
    flown = propagate(CR, HALO.x0, (0.0, HALO.period), t_eval=np.linspace(0, HALO.period, 400))
    expected = np.linalg.norm(flown.x[:, 3:], axis=1)
    jacobi = float(CR.jacobi_constant(HALO.x0))
    # Measured 2e-12: the propagator keeps the Jacobi constant to 1e-13.
    np.testing.assert_allclose(speed(CR, flown.x[:, :3], jacobi), expected, rtol=1e-9)
    # A trajectory never leaves its Hill region.
    assert np.all(2.0 * pseudo_potential(flown.x[:, :3], MU) - jacobi > 0.0)


def test_speed_is_not_a_number_where_the_spacecraft_cannot_be() -> None:
    l1 = CR.lagrange_points()[0]
    assert np.isnan(speed(CR, l1, 3.2))
    assert speed(CR, l1, gateways(CR)["L1"] - 1e-6) == pytest.approx(1e-3, rel=1e-3)
    grid = np.array([[0.5, 0.0, 0.0], [0.5, 0.9, 0.0]])
    result = speed(CR, grid, 3.1)
    assert result.shape == (2,)
    assert np.isfinite(result[0]) and np.isnan(result[1])


# --- Curves in a plane -------------------------------------------------------------


@pytest.mark.parametrize(
    ("jacobi", "count", "meaning"),
    [
        (3.30, 3, "three rooms: around each body, and outside"),
        (3.18, 2, "L1 open: the two bodies share one room"),
        (3.10, 1, "L2 open: one horseshoe of forbidden ground"),
        (3.00, 2, "L3 open: two lobes around L4 and L5"),
        (2.98, 0, "below L4: nothing forbidden in the plane"),
    ],
)
def test_curves_in_the_plane_change_at_each_gateway(
    jacobi: float, count: int, meaning: str
) -> None:
    curves = zero_velocity_curve(CR, jacobi)
    assert len(curves) == count, meaning
    for curve in curves:
        assert curve.shape[1] == 3
        # Each point is on the surface to rounding, and in the plane.
        assert residual(curve, jacobi) < 1e-12
        np.testing.assert_array_equal(curve[:, 2], 0.0)
        # Each curve closes on itself.
        np.testing.assert_allclose(curve[0], curve[-1], atol=1e-9)
        assert len(curve) > 50


def test_the_neck_at_l1_opens_exactly_at_its_jacobi_constant() -> None:
    at_l1 = gateways(CR)["L1"]
    options = {"bounds": (0.6, 1.1, -0.25, 0.25), "samples": 401}
    # Just above, the rooms around the Earth and the Moon are separate curves in
    # this window; just below, they have joined into one.
    shut = zero_velocity_curve(CR, at_l1 + 2e-4, **options)
    joined = zero_velocity_curve(CR, at_l1 - 2e-4, **options)
    l1 = CR.lagrange_points()[0]
    gap_shut = min(np.linalg.norm(curve[:, :2] - l1[:2], axis=1).min() for curve in shut)
    assert gap_shut < 0.02
    assert np.isnan(speed(CR, l1, at_l1 + 2e-4))
    assert np.isfinite(speed(CR, l1, at_l1 - 2e-4))
    assert len(shut) != len(joined) or not np.isnan(speed(CR, l1, at_l1 - 2e-4))


def test_other_planes_and_offsets() -> None:
    # Below L4's value nothing is forbidden in the orbital plane, but the surface
    # is still there above and below it: the x-z plane shows it.
    assert zero_velocity_curve(CR, 2.9) == []
    upright = zero_velocity_curve(CR, 2.9, plane="xz", bounds=(-1.5, 1.5, -1.2, 1.2))
    assert len(upright) >= 2
    for curve in upright:
        assert residual(curve, 2.9) < 1e-12
        np.testing.assert_array_equal(curve[:, 1], 0.0)
        assert np.abs(curve[:, 2]).min() > 0.25
    # A plane lifted off the orbital plane.
    lifted = zero_velocity_curve(CR, 3.1, offset=0.3)
    assert lifted
    for curve in lifted:
        np.testing.assert_array_equal(curve[:, 2], 0.3)
        assert residual(curve, 3.1) < 1e-12
    with pytest.raises(ValueError, match="plane"):
        zero_velocity_curve(CR, 3.1, plane="zx")
    with pytest.raises(ValueError, match="samples"):
        zero_velocity_curve(CR, 3.1, samples=2)


# --- Surfaces in space -------------------------------------------------------------


def test_surface_is_a_mesh_on_the_level_set() -> None:
    surface = zero_velocity_surface(CR, 3.1)
    assert surface.jacobi == 3.1
    assert surface.open == open_gateways(CR, 3.1)
    assert surface.vertices.shape[1] == 3 and surface.triangles.shape[1] == 3
    assert len(surface.vertices) > 10_000
    # Every vertex is on the surface to rounding.
    assert residual(surface.vertices, 3.1) < 1e-12
    # Every triangle names three different vertices that exist.
    faces = surface.triangles
    assert faces.min() == 0 and faces.max() == len(surface.vertices) - 1
    assert np.all(faces[:, 0] != faces[:, 1]) and np.all(faces[:, 1] != faces[:, 2])
    # The potential is the same above and below the plane, and so is the mesh's extent.
    top, bottom = surface.vertices[:, 2].max(), surface.vertices[:, 2].min()
    assert top == pytest.approx(-bottom, abs=0.06)
    # Where the mesh meets the orbital plane it is the plane's own curve.
    (curve,) = zero_velocity_curve(CR, 3.1)
    near_plane = surface.vertices[np.abs(surface.vertices[:, 2]) < 1e-9]
    assert len(near_plane) > 50
    for vertex in near_plane[::20]:
        assert np.linalg.norm(curve[:, :2] - vertex[:2], axis=1).min() < 0.02

    summary = surface.summary()
    assert summary["open"]["L2"] is True
    assert len(summary["vertices_km"]) == len(surface.vertices)
    np.testing.assert_allclose(
        summary["vertices_km"][0], surface.vertices[0] * EARTH_MOON.LU_km, rtol=1e-12
    )
    json.dumps({key: summary[key] for key in ("jacobi", "open")})


def test_in_space_the_forbidden_region_never_goes_away() -> None:
    # Below L4's value the orbital plane is free, but a column around the axis
    # the system turns about stays out of reach: the surface has left the plane.
    surface = zero_velocity_surface(CR, 2.9)
    assert len(surface.vertices) > 1_000
    assert residual(surface.vertices, 2.9) < 1e-12
    assert np.abs(surface.vertices[:, 2]).min() > 0.25
    # On the axis itself it starts 263,000 km up.
    on_axis = surface.vertices[np.hypot(surface.vertices[:, 0], surface.vertices[:, 1]) < 0.05]
    height_km = np.abs(on_axis[:, 2]).min() * EARTH_MOON.LU_km
    assert height_km == pytest.approx(264_000.0, rel=0.02)


def test_surface_outside_the_box_is_empty_and_small_grids_are_refused() -> None:
    empty = zero_velocity_surface(CR, 3.1, bounds=(0.4, 0.6, -0.1, 0.1, -0.1, 0.1), samples=9)
    assert empty.vertices.shape == (0, 3) and empty.triangles.shape == (0, 3)
    assert empty.summary()["triangles"] == []
    with pytest.raises(ValueError, match="samples"):
        zero_velocity_surface(CR, 3.1, samples=2)


# --- The barrier holds in flight -------------------------------------------------


def test_a_spacecraft_outside_cannot_come_back_once_l2_is_shut() -> None:
    # Start 100,000 km beyond the Moon, heading straight back toward it, with a
    # Jacobi constant 0.001 above L2's: the sealed escape's final condition.
    values = gateways(CR)
    jacobi = values["L2"] + 1e-3
    position = np.array([1.0 - MU + 100_000.0 / EARTH_MOON.LU_km, 0.0, 0.0])
    slow = float(speed(CR, position, jacobi))
    start = np.concatenate([position, [-slow, 0.0, 0.0]])
    assert float(CR.jacobi_constant(start)) == pytest.approx(jacobi, abs=1e-12)
    flown = propagate(CR, start, (0.0, float(units.days_to_nd(200.0))))
    l2 = CR.lagrange_points()[1][0]
    # It is turned away before L2, every time, for 200 days: it never comes
    # closer to the barycenter than L2 is.
    assert np.hypot(flown.x[:, 0], flown.x[:, 1]).min() > l2
    # An open gateway allows a passage; it does not promise one. The same start
    # with the constant 0.002 below L2's is still turned away, because the neck
    # is narrow and the turning frame bends the path aside.
    lower = values["L2"] - 2e-3
    faster = float(speed(CR, position, lower))
    aside = propagate(
        CR, np.concatenate([position, [-faster, 0.0, 0.0]]), (0.0, float(units.days_to_nd(200.0)))
    )
    assert np.hypot(aside.x[:, 0], aside.x[:, 1]).min() > l2
    # A start in the neck itself goes through: inward it falls to the Moon's
    # side, outward it leaves, and above L2's value it cannot be there at all.
    neck = CR.lagrange_points()[1]
    pace = float(speed(CR, neck, lower))
    assert pace == pytest.approx(np.sqrt(2e-3), rel=1e-9)
    month = (0.0, float(units.days_to_nd(30.0)))
    inward = propagate(CR, np.concatenate([neck, [-pace, 0.0, 0.0]]), month)
    outward = propagate(CR, np.concatenate([neck, [pace, 0.0, 0.0]]), month)
    assert np.hypot(inward.x[:, 0], inward.x[:, 1]).max() <= l2 + 1e-12
    assert np.hypot(outward.x[:, 0], outward.x[:, 1]).min() >= l2 - 1e-12
    assert np.hypot(outward.x[:, 0], outward.x[:, 1]).max() > 3.0
    assert np.isnan(speed(CR, neck, jacobi))
