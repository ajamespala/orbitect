import math

import casadi as ca
import numpy as np
import pytest

from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.optimize.problem import (
    Constraint,
    Cost,
    Problem,
    outside_sphere,
    surface_floors,
)
from orbitect.optimize.symbolic import split

from tolerances import EPS
from toy_models import DoubleIntegrator

MOON_CENTER = [1.0 - EARTH_MOON.mu, 0.0, 0.0]


def problem(**overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "cost": Cost.CONTROL_ENERGY,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (1.0, 1.0),
    }
    return Problem(**(settings | overrides))


# --- Constraints ------------------------------------------------------------------


def test_constraint_value_and_default_margin() -> None:
    band = Constraint("band", lambda x: x[0] + 2.0 * x[1], lower=-1.0, upper=3.0)
    states = np.array([[0.0, 0.0], [1.0, 1.0], [5.0, 0.0], [-2.0, 0.0]])
    np.testing.assert_array_equal(band.value(states), [0.0, 3.0, 5.0, -2.0])
    # Distance to the nearest bound; negative once outside.
    np.testing.assert_array_equal(band.margin(states), [1.0, 0.0, -2.0, -1.0])
    assert band.margin([0.5, 0.0]) == 1.5
    with pytest.raises(ValueError, match="lower must not exceed upper"):
        Constraint("bad", lambda x: x[0], lower=1.0, upper=0.0)


def test_outside_sphere_margin_is_distance_from_the_surface() -> None:
    radius = 0.2
    sphere = outside_sphere("keepout", MOON_CENTER, radius)
    assert sphere.margin_unit == "LU"
    on_axis = np.array([MOON_CENTER[0] + 0.5, 0.0, 0.0, 9.0, 9.0, 9.0])
    assert sphere.margin(on_axis) == pytest.approx(0.3, rel=4 * EPS)
    inside = np.array([MOON_CENTER[0], 0.1, 0.0, 0.0, 0.0, 0.0])
    assert sphere.margin(inside) == pytest.approx(-0.1, rel=4 * EPS)
    # The solver's smooth form is the squared clearance, with the same sign.
    assert sphere.value(on_axis) == pytest.approx(0.5**2 - radius**2, rel=4 * EPS)
    assert sphere.value(inside) < 0.0

    in_km = outside_sphere("keepout", MOON_CENTER, radius, scales=EARTH_MOON)
    assert in_km.margin_unit == "km"
    assert in_km.margin(on_axis) == pytest.approx(0.3 * EARTH_MOON.LU_km, rel=4 * EPS)


def test_constraint_is_one_expression_for_numbers_and_symbols() -> None:
    sphere = outside_sphere("keepout", MOON_CENTER, 0.2)
    x = ca.SX.sym("x", 6)
    symbolic = ca.Function("g", [x], [sphere.function(split(x))])
    rng = np.random.default_rng(3)
    for state in rng.uniform(-2.0, 2.0, size=(10, 6)):
        assert float(symbolic(state)) == pytest.approx(float(sphere.value(state)), rel=16 * EPS)


def test_surface_floors_measure_altitude_above_each_body() -> None:
    earth_floor, moon_floor = surface_floors(EARTH_MOON, EARTH, MOON)
    assert (earth_floor.name, moon_floor.name) == ("Earth surface", "Moon surface")
    assert earth_floor.margin_unit == moon_floor.margin_unit == "km"
    lu = EARTH_MOON.LU_km
    # 100 km above the Moon on the far side, and 500 km above the Earth toward +y.
    over_moon = [EARTH_MOON.x_secondary + (MOON.radius_km + 100.0) / lu, 0.0, 0.0, 0.0, 0.0, 0.0]
    over_earth = [EARTH_MOON.x_primary, (EARTH.radius_km + 500.0) / lu, 0.0, 0.0, 0.0, 0.0]
    assert moon_floor.margin(over_moon) == pytest.approx(100.0, abs=1e-6)
    assert earth_floor.margin(over_earth) == pytest.approx(500.0, abs=1e-6)
    # Inside a body the margin is negative and the solver's form of it too.
    center = [EARTH_MOON.x_secondary, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert moon_floor.margin(center) == pytest.approx(-MOON.radius_km, rel=1e-12)
    assert moon_floor.value(center) < 0.0 < moon_floor.value(over_moon)
    # From the Moon's center the Earth is one length unit away.
    assert earth_floor.margin(center) == pytest.approx(lu - EARTH.radius_km, rel=1e-12)


def test_outside_sphere_validates_inputs() -> None:
    with pytest.raises(ValueError, match="shape"):
        outside_sphere("bad", [0.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="positive"):
        outside_sphere("bad", MOON_CENTER, 0.0)


# --- Problems ---------------------------------------------------------------------


def test_problem_stores_read_only_copies() -> None:
    x0 = np.array([0.0, 0.0])
    p = problem(x0=x0, xf=[1.0, math.nan])
    x0[0] = 5.0
    assert p.x0[0] == 0.0
    with pytest.raises(ValueError):
        p.x0[0] = 1.0
    assert p.xf is not None and math.isnan(p.xf[1])
    assert p.scales is EARTH_MOON


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"x0": [0.0, 0.0, 0.0]}, "x0 must have shape"),
        ({"control_lower": [-1.0, -1.0]}, "control_lower must have shape"),
        ({"control_lower": [2.0]}, "must not exceed"),
        ({"x0": [math.nan, 0.0]}, "finite"),
        ({"tf_bounds": (0.0, 1.0)}, "tf_bounds"),
        ({"tf_bounds": (2.0, 1.0)}, "tf_bounds"),
        ({"tf_bounds": (1.0, math.inf)}, "tf_bounds"),
        ({"xf": [1.0]}, "xf must have shape"),
        ({"cost": Cost.L1_CONTROL, "control_lower": [0.5]}, "include zero"),
    ],
)
def test_problem_rejects_bad_input(overrides: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        problem(**overrides)


def test_problem_rejects_a_start_that_breaks_a_path_constraint() -> None:
    floor = Constraint("floor", lambda x: x[0], lower=1.0)
    with pytest.raises(ValueError, match="x0 violates the path constraint 'floor'"):
        problem(path=[floor])
    assert problem(x0=[2.0, 0.0], path=[floor]).path == (floor,)
