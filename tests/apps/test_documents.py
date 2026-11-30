"""JSON documents: units, frames and values match the engine's results."""

import json
import math

import numpy as np
import pytest

from orbitect.apps.documents import (
    OPTIONS_SCHEMA,
    ORBIT_SCHEMA,
    SOLVE_SCHEMA,
    mission_document,
    options_document,
    orbit_document,
    solve_document,
)
from orbitect.apps.missions import DESTINATIONS, Mission, MissionResult, Vehicle
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.catalog import list_orbits, load_orbit

from tolerances import ROUNDTRIP_RTOL

LU = EARTH_MOON.LU_km


def strict_json(document: dict) -> dict:
    """Round-trip through JSON, refusing NaN and infinity as a browser would."""
    return json.loads(json.dumps(document, allow_nan=False))


# --- Options ---------------------------------------------------------------------------


def test_options_list_every_start_and_destination() -> None:
    options = strict_json(options_document())
    assert options["schema"] == OPTIONS_SCHEMA
    assert [s["id"] for s in options["starts"]] == list(list_orbits())
    assert [d["id"] for d in options["destinations"]] == list(DESTINATIONS)
    for entry in options["starts"] + options["destinations"]:
        assert entry["label"] and entry["description"].endswith(".")
    halo = options["starts"][0]
    assert halo["period_days"] == pytest.approx(6.4328, abs=1e-4)  # brief: 6.4328 days
    assert halo["moon_distance_km"] == pytest.approx(70_622.0, abs=1.0)


def test_options_defaults_pose_the_default_mission() -> None:
    defaults = options_document()["defaults"]
    assert defaults == mission_document(Mission())
    assert defaults == {
        "start": "halo_l2_southern",
        "destination": "leave_earth_moon",
        "vehicle": {"mass_kg": 1000.0, "thrust_n": 1.0, "exhaust_velocity_ms": 3000.0},
        "options": {"keepout_km": 62112.0, "max_days": 120.0, "free_departure": False},
    }
    custom = Mission(
        start="distant_retrograde",
        vehicle=Vehicle(thrust_n=2.0),
        max_days=60.0,
        free_departure=True,
    )
    document = mission_document(custom)
    rebuilt = Mission(
        start=document["start"],
        destination=document["destination"],
        vehicle=Vehicle(**document["vehicle"]),
        **document["options"],
    )
    assert rebuilt == custom


def test_options_geometry_is_the_earth_moon_system() -> None:
    system = options_document()["system"]
    assert system["frame"] == "rotating"
    earth, moon = system["bodies"]
    assert (earth["name"], moon["name"]) == ("Earth", "Moon")
    # The bodies are one length unit apart with the barycenter between them.
    assert moon["position_km"][0] - earth["position_km"][0] == pytest.approx(LU, rel=1e-15)
    assert earth["position_km"][0] == pytest.approx(-EARTH_MOON.mu * LU, rel=1e-15)
    assert earth["radius_km"] == pytest.approx(6378.137)
    assert moon["radius_km"] == pytest.approx(1737.4)
    # One turn of the frame per 2 pi time units: 27.85 days with JPL's catalog
    # units, which use a 389,703 km length unit (the real month is 27.32 days).
    turn_days = 2.0 * math.pi / system["rotation_rate_rad_per_day"]
    assert turn_days == pytest.approx(2.0 * math.pi * EARTH_MOON.TU_s / 86400.0, rel=1e-15)
    assert turn_days == pytest.approx(27.85, abs=0.01)
    assert system["time_unit_days"] * 86400.0 == pytest.approx(EARTH_MOON.TU_s, rel=1e-15)
    points = {p["name"]: p["position_km"] for p in system["lagrange_points"]}
    assert list(points) == ["L1", "L2", "L3", "L4", "L5"]
    # L1 and L2 sit about 58,000 and 64,500 km either side of the Moon.
    assert moon["position_km"][0] - points["L1"][0] == pytest.approx(58_800.0, rel=0.01)
    assert points["L2"][0] - moon["position_km"][0] == pytest.approx(65_400.0, rel=0.01)
    # L4 makes an equilateral triangle with the Earth and the Moon.
    to_earth = math.dist(points["L4"], earth["position_km"])
    to_moon = math.dist(points["L4"], moon["position_km"])
    assert to_earth == pytest.approx(LU, rel=1e-12) and to_moon == pytest.approx(LU, rel=1e-12)


def test_options_limits_match_what_a_mission_accepts() -> None:
    limits = options_document()["limits"]
    assert limits == {"keepout_km": {"min": 1737.4}, "max_days": {"min": 2.0, "max": 365.0}}
    Mission(start="low_prograde_eastern", keepout_km=limits["keepout_km"]["min"])
    Mission(max_days=limits["max_days"]["min"])
    Mission(max_days=limits["max_days"]["max"])


# --- Orbits ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["halo_l2_southern", "distant_retrograde", "lyapunov_l1"])
def test_orbit_document_closes_after_one_period(name: str) -> None:
    orbit = load_orbit(name)
    document = strict_json(orbit_document(name))
    assert document["schema"] == ORBIT_SCHEMA and document["frame"] == "rotating"
    path = np.array(document["position_km"])
    assert path.shape == (361, 3)
    np.testing.assert_allclose(path[0], orbit.x0[:3] * LU, rtol=ROUNDTRIP_RTOL, atol=1e-9)
    # Periodic: the last sample is back at the first, to well under a kilometer.
    assert np.linalg.norm(path[-1] - path[0]) < 0.5
    assert document["t_days"][0] == 0.0
    assert document["t_days"][-1] == pytest.approx(orbit.period_days, rel=1e-14)
    assert np.all(np.diff(document["t_days"]) > 0.0)


def test_orbit_samples_are_evenly_spaced_along_the_path() -> None:
    # The halo's speed varies eightfold around the orbit; the spacing must not.
    path = np.array(orbit_document("halo_l2_southern")["position_km"])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert steps.max() / steps.min() < 1.05
    times = np.diff(orbit_document("halo_l2_southern")["t_days"])
    assert times.max() / times.min() > 5.0


def test_orbit_document_rejects_bad_input() -> None:
    with pytest.raises(KeyError, match="unknown orbit"):
        orbit_document("no_such_orbit")
    with pytest.raises(ValueError, match="at least 2"):
        orbit_document("halo_l2_southern", points=1)


# --- Solves ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def document(result: MissionResult) -> dict:
    return strict_json(solve_document(result))


def test_solve_summary_has_the_headline_numbers(document: dict, result: MissionResult) -> None:
    assert document["schema"] == SOLVE_SCHEMA
    assert document["request"] == mission_document(Mission())
    summary = document["summary"]
    assert summary == {
        "delta_v_ms": result.delta_v_ms,
        "propellant_kg": result.propellant_kg,
        "duration_days": result.duration_days,
        "departure_days": 0.0,
        "passed": True,
        "verdict": "The trajectory can be flown and is a local optimum",
    }
    # The reference escape: 264.6 m/s, 84.4 kg of propellant, 42.5 days (escape page).
    assert summary["delta_v_ms"] == pytest.approx(264.6, abs=0.3)
    assert summary["propellant_kg"] == pytest.approx(84.4, abs=0.1)
    assert summary["duration_days"] == pytest.approx(42.5, abs=0.3)


def test_solve_trajectory_is_the_flown_one_in_km(document: dict, result: MissionResult) -> None:
    trajectory = document["trajectory"]
    assert trajectory["frame"] == "rotating" and trajectory["source"] == "propagated"
    t = np.array(trajectory["t_days"])
    r = np.array(trajectory["position_km"])
    v = np.array(trajectory["velocity_kms"])
    assert r.shape == (t.size, 3) and v.shape == (t.size, 3)
    assert t[0] == 0.0 and np.all(np.diff(t) > 0.0)
    assert t[-1] == pytest.approx(result.duration_days, rel=1e-12)
    # It starts at the halo's apolune and ends 1.5 million km out.
    np.testing.assert_allclose(r[0], [396521.2, 0.0, -69670.2], atol=0.1)
    assert np.linalg.norm(r[-1]) == pytest.approx(1.5e6, abs=1.0)
    assert np.linalg.norm(v[0]) == pytest.approx(0.0948, abs=1e-4)  # km/s, from the catalog
    # Converting back recovers the report's nondimensional states.
    np.testing.assert_allclose(
        units.state_to_nd(np.hstack([r, v])), result.report.x, rtol=1e-12, atol=1e-12
    )


def test_solve_control_is_the_thrust_history_in_ms2(document: dict, result: MissionResult) -> None:
    control = document["control"]
    assert control["frame"] == "rotating" and control["interpolation"] == "linear"
    assert control["limit_ms2"] == 1e-3 and control["limit_type"] == "per_axis"
    t = np.array(control["t_days"])
    a = np.array(control["acceleration_ms2"])
    assert a.shape == (result.solution.t.size, 3) and t.size == a.shape[0]
    assert np.abs(a).max() == pytest.approx(1e-3, rel=1e-6)
    # Integrating the magnitude over time, in SI units, gives the delta-v back.
    speed = np.linalg.norm(a, axis=1)
    dv = np.sum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t)) * 86400.0
    assert dv == pytest.approx(document["summary"]["delta_v_ms"], rel=2e-3)
    assert control["t_days"][-1] == document["trajectory"]["t_days"][-1]


def test_solve_reports_carry_the_feasibility_report(document: dict, result: MissionResult) -> None:
    # A list: each report is a question with its own answer.
    assert [report["id"] for report in document["reports"]] == ["feasibility", "optimality"]
    report = document["reports"][0]
    assert report["title"] == "Can it be flown?" and report["passed"] is True
    assert "flown through the propagator" in report["method"]
    assert [c["name"] for c in report["checks"]] == [c.name for c in result.report.checks]
    for row, check in zip(report["checks"], result.report.checks, strict=True):
        assert row == {
            "name": check.name,
            "desired": check.desired,
            "value": check.value,
            "passed": check.passed,
        }
    # The surfaces of the Earth and the Moon are checked along with the keep-out zone.
    names = " ".join(c["name"] for c in report["checks"])
    assert "Lunar keepout" in names and "Earth surface" in names


def test_solve_reports_carry_the_pontryagin_report(document: dict, result: MissionResult) -> None:
    report = document["reports"][1]
    assert report["title"] == "Is it a local optimum?" and report["passed"] is True
    assert "Pontryagin's conditions" in report["method"]
    assert "better trajectory may still exist" in report["method"]
    assert result.optimality is not None
    assert [c["name"] for c in report["checks"]] == [c.name for c in result.optimality.checks]
    assert all(c["passed"] for c in report["checks"])
    assert any(c["name"].startswith("Thrust law") for c in report["checks"])


def test_solve_prices_say_what_each_limit_costs(document: dict, result: MissionResult) -> None:
    assert result.optimality is not None
    prices = {price["name"]: price for price in document["prices"]}
    assert list(prices) == [price.name for price in result.optimality.prices]
    # Escape page: 0.0070 m/s per km of keepout radius, touched once near day 4.
    keepout = prices["Lunar keepout"]
    assert keepout["unit"] == "m/s per km" and keepout["active"].startswith("day 4.")
    assert keepout["value"] == pytest.approx(0.0070, abs=2e-4)
    # A limit the flight never reaches costs nothing.
    assert prices["Earth surface"] == {
        "name": "Earth surface",
        "active": "no",
        "value": 0.0,
        "unit": "m/s per km",
    }
    assert all(price["value"] >= 0.0 for price in prices.values())


def test_a_result_without_the_optimality_check_has_one_report(result: MissionResult) -> None:
    from dataclasses import replace

    document = strict_json(solve_document(replace(result, optimality=None)))
    assert [report["id"] for report in document["reports"]] == ["feasibility"]
    assert document["prices"] == []
    assert document["summary"]["verdict"] == "The trajectory can be flown"


def test_solve_measures_report_every_measure(document: dict, result: MissionResult) -> None:
    measures = document["measures"]
    assert measures == result.solution.measures()
    assert measures["minimized"] == "Per-axis thrust effort"
    assert measures["delta_v_ms"] == document["summary"]["delta_v_ms"]
    assert measures["flight_days"] == document["summary"]["duration_days"]
    # The per-axis effort exceeds the delta-v whenever two axes fire together:
    # 337.5 m/s against 264.7 m/s in the reference.
    assert measures["per_axis_effort_ms"] == pytest.approx(337.5, rel=0.01)
    assert measures["thrust_energy_m2s3"] > 0.0


def test_solve_scene_and_solver_blocks(document: dict, result: MissionResult) -> None:
    scene = document["scene"]
    assert scene["keepout"]["radius_km"] == 62112.0
    assert scene["keepout"]["center_km"] == [pytest.approx((1 - EARTH_MOON.mu) * LU), 0.0, 0.0]
    assert scene["target"]["radius_km"] == pytest.approx(1.5e6, rel=1e-12)
    assert scene["target"]["center_km"] == [0.0, 0.0, 0.0]
    solver = document["solver"]
    assert solver["converged"] is True and solver["status"] == "Solve_Succeeded"
    assert solver["nodes"] == result.solution.t.size
    assert solver["cost_type"] == "l1_control"
    assert solver["cost"] == pytest.approx(0.3311, abs=5e-4)  # Escape page


def test_non_finite_values_never_reach_json(result: MissionResult) -> None:
    from dataclasses import replace

    from orbitect.verify.feasibility import Check

    broken = replace(
        result.report, checks=(*result.report.checks, Check("Broken", "<= 1", math.nan, False))
    )
    document = strict_json(solve_document(replace(result, report=broken)))
    assert document["reports"][0]["checks"][-1]["value"] is None
    assert document["reports"][0]["passed"] is False and document["summary"]["passed"] is False
