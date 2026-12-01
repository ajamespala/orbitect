"""Plain-data views of a solution and its two reports, for tables and front ends."""

import json
import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ImpulsiveControl, ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, solve
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_control
from orbitect.verify.feasibility import Check, FeasibilityReport, feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

from toy_models import FreeParticle

UNIT_ENDINGS = ("_ms", "_km", "_kms", "_days", "_ms2", "_m2s3", "_fraction")


@pytest.fixture(scope="module")
def transfer() -> Solution:
    """A short transfer off the reference halo with a thruster on each axis."""
    model = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    times = np.linspace(0.0, 0.4, 25)
    coast = propagate(model, halo.x0, (0.0, 0.4), t_eval=times)
    problem = Problem(
        model=AccelerationControl(model),
        x0=halo.x0,
        xf=coast.x[-1] + [0.02, -0.01, 0.015, 0.03, 0.02, -0.01],
        cost=Cost.CONTROL_ENERGY,
        control_lower=-0.6 * np.ones(3),
        control_upper=0.6 * np.ones(3),
        tf_bounds=(0.4, 0.4),
    )
    return solve(problem, Guess(times, coast.x, np.zeros((25, 3))))


@pytest.fixture(scope="module")
def reports(transfer: Solution) -> tuple[FeasibilityReport, PontryaginReport]:
    return feasibility_report(transfer), pontryagin_report(transfer)


def test_solution_summary_has_the_headline_numbers(transfer: Solution) -> None:
    summary = transfer.summary()
    assert summary["converged"] is True
    assert summary["status"] == "Solve_Succeeded"
    assert summary["nodes"] == transfer.t.size
    assert summary["mesh_intervals"] == transfer.mesh.size - 1
    assert summary["iterations"] == transfer.iterations
    assert summary["cost"] == pytest.approx(transfer.cost)
    assert summary["minimized"] == "Thrust energy"
    # Everything measures() reports is there, under the same keys.
    for key, value in transfer.measures().items():
        assert summary[key] == value
    assert summary["delta_v_ms"] == pytest.approx(transfer.delta_v_ms)
    assert summary["flight_days"] == pytest.approx(float(units.time_to_days(0.4)))
    assert summary["departure_days"] == 0.0
    assert "burns" not in summary and "propellant_fraction" not in summary
    # Every number is a plain float, and every physical one says its unit.
    json.dumps(summary)
    physical = {"delta_v_ms", "per_axis_effort_ms", "thrust_energy_m2s3", "flight_days"}
    assert physical <= set(summary)
    assert all(key.endswith(UNIT_ENDINGS) for key in physical | {"departure_days"})


def test_solution_rows_give_every_node_in_engineering_units(transfer: Solution) -> None:
    rows = transfer.rows()
    assert len(rows) == transfer.t.size
    assert set(rows[0]) == {
        "t_days",
        "state",
        "control",
        "acceleration_ms2",
        "position_km",
        "velocity_kms",
    }
    assert rows[0]["t_days"] == 0.0
    assert rows[-1]["t_days"] == pytest.approx(float(units.time_to_days(0.4)))
    k = 7
    assert rows[k]["state"] == pytest.approx(list(transfer.x[k]))
    assert rows[k]["control"] == pytest.approx(list(transfer.u[k]))
    np.testing.assert_allclose(rows[k]["position_km"], transfer.x[k, :3] * EARTH_MOON.LU_km)
    np.testing.assert_allclose(rows[k]["velocity_kms"], transfer.x[k, 3:] * EARTH_MOON.VU_kms)
    np.testing.assert_allclose(
        rows[k]["acceleration_ms2"], transfer.u[k] * EARTH_MOON.AU_kms2 * 1e3
    )
    json.dumps(rows)


def test_a_solution_with_mass_reports_it() -> None:
    exhaust, gain = 2.0, 0.6
    model = ThrustWithMass(FreeParticle(), exhaust, "single")
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 1.0],
        cost=Cost.DELTA_V,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(0.5, 3.0),
        terminal=[Constraint("Speed", lambda x: x[1], lower=gain)],
    )
    t = np.linspace(0.0, 1.5, 16)
    push = np.full((16, 1), 0.3)
    guess = Guess(t, propagate_control(model, problem.x0, t, push)[1], push)
    solution = solve(problem, guess, mesh=20)
    summary = solution.summary()
    # The rocket equation: a gain of 0.6 at an exhaust velocity of 2.
    assert summary["propellant_fraction"] == pytest.approx(
        1.0 - math.exp(-gain / exhaust), rel=1e-6
    )
    rows = solution.rows()
    assert rows[0]["mass_fraction"] == 1.0
    assert rows[-1]["mass_fraction"] == pytest.approx(math.exp(-gain / exhaust), rel=1e-6)
    # A two-component position and velocity is not a place in space: no km.
    assert "position_km" not in rows[0]
    json.dumps([summary, rows])


def test_a_solution_with_instant_burns_lists_them() -> None:
    length, duration = 1.0, 3.0
    problem = Problem(
        model=ImpulsiveControl(FreeParticle()),
        x0=[0.0, 0.0],
        xf=[length, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(duration, duration),
    )
    t = np.linspace(0.0, duration, 11)
    guess = Guess(t, np.column_stack([length * t / duration, np.zeros(11)]), np.zeros((11, 1)))
    solution = solve(problem, guess, mesh=10)
    burns = solution.summary()["burns"]
    # Start moving at the beginning, stop at the end: two burns of L / T.
    assert len(burns) == 2
    to_ms = 1e3 * float(units.velocity_to_kms(1.0))
    assert burns[0]["t_days"] == pytest.approx(0.0, abs=1e-9)
    assert burns[1]["t_days"] == pytest.approx(float(units.time_to_days(duration)))
    assert burns[0]["size_ms"] == pytest.approx(length / duration * to_ms, rel=1e-6)
    assert burns[0]["delta_v_ms"] == pytest.approx([length / duration * to_ms], rel=1e-6)
    assert burns[1]["delta_v_ms"][0] < 0.0
    json.dumps(burns)


def test_feasibility_report_as_plain_data(
    reports: tuple[FeasibilityReport, PontryaginReport],
) -> None:
    report = reports[0]
    rows = report.rows()
    assert len(rows) == len(report.checks)
    assert rows[0] == report.checks[0].row()
    assert set(rows[0]) == {"name", "desired", "value", "passed"}
    summary = report.summary()
    assert summary["passed"] is True
    assert summary["verdict"] == "The trajectory can be flown"
    assert summary["checks"] == rows
    assert summary["average_position_error_km"] == pytest.approx(report.position_error_km.mean())
    assert summary["largest_position_error_km"] == pytest.approx(report.position_error_km.max())
    assert summary["endpoint_position_error_km"] == pytest.approx(report.position_error_km[-1])
    assert summary["endpoint_velocity_error_ms"] == pytest.approx(report.velocity_error_ms[-1])
    numbers = set(summary) - {"passed", "verdict", "checks"}
    assert all(key.endswith(UNIT_ENDINGS) for key in numbers)
    json.dumps(summary)


def test_a_failed_check_and_a_value_that_is_not_a_number() -> None:
    assert Check("Gap [km]", "<= 1", math.nan, False).row() == {
        "name": "Gap [km]",
        "desired": "<= 1",
        "value": None,
        "passed": False,
    }
    failed = FeasibilityReport(
        (Check("Gap [km]", "<= 1", 3.0, False),),
        np.zeros(2),
        np.zeros((2, 2)),
        np.array([0.0, 3.0]),
        np.array([0.0, 0.1]),
    )
    summary = failed.summary()
    assert summary["passed"] is False
    assert summary["verdict"] == "One or more checks failed"
    assert summary["checks"][0]["value"] == 3.0


def test_pontryagin_report_as_plain_data(
    reports: tuple[FeasibilityReport, PontryaginReport],
) -> None:
    report = reports[1]
    rows = report.rows()
    assert [row["name"] for row in rows] == [check.name for check in report.checks]
    prices = report.price_rows()
    assert len(prices) == len(report.prices)
    assert set(prices[0]) == {"name", "active", "value", "unit"}
    first = report.prices[0]
    assert prices[0] == {
        "name": first.name,
        "active": first.active,
        "value": first.value,
        "unit": first.unit,
    }
    summary = report.summary()
    assert summary["passed"] is True
    assert summary["verdict"] == "The trajectory meets Pontryagin's conditions for a local optimum"
    assert summary["checks"] == rows and summary["prices"] == prices
    assert summary["hamiltonian_expected"] == pytest.approx(report.hamiltonian_expected)
    json.dumps(summary)
