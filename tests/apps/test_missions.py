"""Missions: plain choices become a problem, a solve and a checked answer."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from orbitect.apps.documents import solve_document
from orbitect.apps.missions import (
    DESTINATIONS,
    MOON_RADIUS_KM,
    STOP_COUNT,
    Mission,
    MissionError,
    MissionResult,
    NoTrajectoryError,
    Progress,
    TimeLimitError,
    Vehicle,
    ephemeris_available,
    fly,
    moon_distance_km,
    start_label,
)
from orbitect.core import units
from orbitect.models.cr3bp import CR3BP
from orbitect.optimize import Cost
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.verify.benchmarks import ESCAPE_REFERENCE, escape_problem


def test_default_mission_is_the_reference_escape() -> None:
    posed, benchmark = Mission().problem(), escape_problem()
    np.testing.assert_array_equal(posed.x0, benchmark.x0)
    np.testing.assert_array_equal(posed.control_upper, benchmark.control_upper)
    np.testing.assert_array_equal(posed.control_lower, benchmark.control_lower)
    assert posed.tf_bounds == benchmark.tf_bounds
    assert posed.cost is Cost.L1_CONTROL
    assert [c.name for c in posed.path] == [c.name for c in benchmark.path]
    assert [c.name for c in posed.terminal] == ["Final distance from barycenter"]
    probe = [0.3, 0.2, 0.1, 0.0, 0.0, 0.0]
    assert posed.path[0].margin(probe) == benchmark.path[0].margin(probe)


def test_vehicle_sets_the_thrust_acceleration() -> None:
    # 1 N on 1,000 kg is the reference's 0.001 m/s^2; 2 N on 500 kg is four times that.
    assert Vehicle().acceleration_ms2 == 1e-3
    strong = Mission(vehicle=Vehicle(mass_kg=500.0, thrust_n=2.0)).problem()
    np.testing.assert_allclose(
        strong.control_upper, 4.0 * Mission().problem().control_upper, rtol=1e-15
    )


def test_mission_options_reach_the_problem() -> None:
    posed = Mission(start="distant_retrograde", keepout_km=50_000.0, max_days=60.0).problem()
    np.testing.assert_array_equal(posed.x0, load_orbit("distant_retrograde").x0)
    assert posed.tf_bounds[1] == pytest.approx(float(units.days_to_nd(60.0)), rel=1e-15)
    on_the_zone = [posed.scales.x_secondary + 50_000.0 / posed.scales.LU_km, 0, 0, 0, 0, 0]
    assert posed.path[0].margin(on_the_zone) == pytest.approx(0.0, abs=1e-6)  # km


def test_free_departure_opens_a_window_on_the_start_orbit() -> None:
    fixed, free = Mission(), Mission(free_departure=True)
    assert fixed.problem().departure_window is None
    window = free.problem().departure_window
    # The halo is outside the keep-out zone for 1.31 days either side of apolune
    # (escape page).
    days = [float(units.time_to_days(edge)) for edge in window]
    assert days == pytest.approx([-1.31, 1.31], abs=0.01)
    # The first stage of a solve always leaves from the catalog state.
    assert free.problem(free_departure=False).departure_window is None
    assert fixed.problem(free_departure=True).departure_window == window


def test_stay_out_destination_adds_the_final_jacobi_constraint() -> None:
    mission = Mission(destination="leave_and_stay_out")
    assert [c.name for c in mission.problem().terminal] == [
        "Final distance from barycenter",
        "Final Jacobi constant",
    ]
    # The first stage of the solve is the plain departure.
    assert len(mission.problem(close_corridor=False).terminal) == 1
    assert DESTINATIONS["leave_and_stay_out"].close_corridor
    assert not DESTINATIONS["leave_earth_moon"].close_corridor


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"start": "no_such_orbit"}, "unknown_start"),
        ({"destination": "mars"}, "unknown_destination"),
        ({"keepout_km": MOON_RADIUS_KM - 1.0}, "invalid_value"),
        ({"keepout_km": math.nan}, "invalid_value"),
        ({"max_days": 1.0}, "invalid_value"),
        ({"max_days": 1000.0}, "invalid_value"),
        ({"max_days": math.inf}, "invalid_value"),
        # The low lunar orbit is about 31,000 km from the Moon, inside the default zone.
        ({"start": "low_prograde_eastern"}, "start_in_keepout"),
    ],
)
def test_bad_missions_are_refused_in_plain_words(changes: dict, code: str) -> None:
    with pytest.raises(MissionError) as caught:
        Mission(**changes)
    assert caught.value.code == code
    assert caught.value.message.endswith(".")


@pytest.mark.parametrize("field", ["mass_kg", "thrust_n", "exhaust_velocity_ms"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_vehicle_values_must_be_positive(field: str, value: float) -> None:
    with pytest.raises(MissionError) as caught:
        Vehicle(**{field: value})
    assert caught.value.code == "invalid_value"


def test_a_start_inside_the_zone_works_once_the_zone_is_shrunk() -> None:
    low = load_orbit("low_prograde_eastern")
    assert moon_distance_km(low) == pytest.approx(30_796.0, abs=1.0)
    mission = Mission(start="low_prograde_eastern", keepout_km=MOON_RADIUS_KM)
    assert mission.problem().path[0].margin(low.x0) == pytest.approx(
        moon_distance_km(low) - MOON_RADIUS_KM, rel=1e-12
    )


def test_every_shipped_orbit_has_a_distinct_label() -> None:
    labels = [start_label(name) for name in list_orbits()]
    assert len(set(labels)) == len(labels)
    assert all("_" not in label for label in labels)
    assert start_label("some_new_orbit") == "Some new orbit"


# --- Real solves ---------------------------------------------------------------------


def test_default_mission_reproduces_the_reference_escape(result: MissionResult) -> None:
    assert result.passed
    assert result.verdict == "The trajectory can be flown and is a local optimum"
    assert result.feasible and result.locally_optimal is True
    assert result.delta_v_ms == pytest.approx(ESCAPE_REFERENCE.delta_v_ms, rel=0.01)
    # The reference's 84.4 kg is the rocket equation on the Euclidean delta-v, a
    # convention; the viewer reports what the vehicle burns (see the next test).
    on_delta_v = 1000.0 * (1.0 - math.exp(-result.delta_v_ms / 3000.0))
    assert on_delta_v == pytest.approx(ESCAPE_REFERENCE.propellant_kg, rel=0.01)
    assert 40.0 < result.duration_days < 46.0
    assert result.report.passed and result.solution.success


def test_propellant_follows_the_vehicle(result: MissionResult) -> None:
    # A thruster on each axis burns on each axis it fires: the rocket equation,
    # m0 (1 - exp(-effort / ve)), on the per-axis effort, not the delta-v.
    effort = result.solution.summary()["per_axis_effort_ms"]
    assert result.spent_ms == effort > result.delta_v_ms
    expected = 1000.0 * (1.0 - math.exp(-effort / 3000.0))
    assert result.propellant_kg == pytest.approx(expected, rel=1e-12)
    assert result.propellant_kg == pytest.approx(106.2, abs=0.3)


@pytest.mark.parametrize(
    "changes",
    [
        {"engine": "warp"},
        {"minimize": "noise"},
        {"engine": "instant", "minimize": "time"},
        {"engine": "single", "minimize": "energy"},
        {"engine": "instant", "track_mass": True},
        {"track_mass": True, "minimize": "energy"},
    ],
)
def test_choices_that_do_not_go_together_are_refused(changes: dict) -> None:
    with pytest.raises(MissionError) as caught:
        Mission(**changes)
    assert caught.value.code == "invalid_value"


def test_the_choices_reach_the_problem() -> None:
    instant = Mission(engine="instant").problem()
    assert instant.cost is Cost.DELTA_V and type(instant.model).__name__ == "ImpulsiveControl"
    single = Mission(engine="single").problem()
    assert single.control_norm_max is not None and single.cost is Cost.DELTA_V
    assert Mission(minimize="energy").problem().cost is Cost.CONTROL_ENERGY
    assert Mission(minimize="time").problem().cost is Cost.TIME
    assert Mission(track_mass=True).problem().model.mass_index is not None
    # The stages that lead to the chosen problem are thrusters minimizing propellant.
    lead = Mission(engine="instant", minimize="propellant").problem(variant=False)
    assert lead.cost is Cost.L1_CONTROL and lead.control_norm_max is None


def test_the_electric_engine_is_posed_at_constant_power_with_its_tanks() -> None:
    mission = Mission(engine="electric", vehicle=Vehicle(power_w=3000.0, efficiency=0.6))
    electric = mission.problem()
    assert type(electric.model).__name__ == "PowerLimitedThrust"
    # 1.8 W of jet power for each kg of the 1,000 kg spacecraft.
    assert electric.model.specific_power == pytest.approx(
        float(units.specific_power_to_nd(1.8)), rel=1e-14
    )
    assert electric.cost is Cost.CONTROL_ENERGY and electric.control_norm_max is not None
    # Its largest thrust is at the lowest specific impulse of a typical Hall
    # thruster: 2 x 1,800 W / (9.80665 m/s^2 x 1,500 s) = 0.245 N, for 1,000 kg.
    vehicle = mission.vehicle
    assert vehicle.electric_max_thrust_n == pytest.approx(0.24473, abs=1e-5)
    assert vehicle.electric_min_thrust_n == pytest.approx(0.12237, abs=1e-5)
    limit_ms2 = 1e3 * float(units.accel_to_kms2(electric.control_norm_max))
    assert limit_ms2 == pytest.approx(1e-3 * vehicle.electric_max_thrust_n, rel=1e-12)
    assert smooth_limit(mission) == pytest.approx(electric.control_norm_max, rel=1e-14)
    # The thrust can only lower it.
    capped = Vehicle(thrust_n=0.1).electric_max_thrust_n
    assert capped == 0.1
    assert mission.carries_mass and mission.varied
    # The 200 kg in the tanks is a lower limit on the final mass.
    tank = electric.terminal[-1]
    assert tank.name == "Propellant on board" and tank.lower == pytest.approx(0.8)
    # The stages that lead to it carry no mass and no tank; the smooth one is one
    # engine minimizing thrust energy, the electric engine's starting point.
    lead = mission.problem(variant=False)
    assert lead.x0.size == 6 and "Propellant on board" not in [c.name for c in lead.terminal]
    smooth = mission.smooth_problem()
    assert smooth.cost is Cost.CONTROL_ENERGY and smooth.x0.size == 6
    assert smooth.control_norm_max is not None
    # The electric engine carries the mass whatever the box says.
    assert Mission(engine="electric", track_mass=True).problem().x0.size == 7


def smooth_limit(mission: Mission) -> float:
    limit = mission.smooth_problem().control_norm_max
    assert limit is not None
    return limit


def test_the_band_of_specific_impulse_must_make_sense() -> None:
    with pytest.raises(MissionError, match="at least the lowest"):
        Vehicle(isp_min_s=3000.0, isp_max_s=2000.0)
    with pytest.raises(MissionError, match="Lowest specific impulse"):
        Vehicle(isp_min_s=0.0)


@pytest.mark.slow
def test_a_typical_hall_thruster_cannot_leave_and_says_what_it_needs() -> None:
    # About 45 s. At 3 kW and 1,500 to 3,000 s the engine pushes at most 0.245 N:
    # that cannot clear the keep-out zone, and the escape needs at least 0.526 N,
    # flat out for 5.7 days (the engine's own figures), whatever the flight time.
    from orbitect.apps.documents import error_details

    with pytest.raises(NoTrajectoryError) as caught:
        fly(Mission(engine="electric"))
    said = str(caught.value)
    assert "at 3,000 W it pushes at most 0.245 N (at 1,500 s specific impulse)" in said
    assert "needs at least 0.53 N (yours: 0.245 N), flat out for the first 5.7 days" in said
    assert "smaller keep-out zone or a lighter spacecraft" in said
    least = error_details(caught.value)["least_thrust"]
    assert least["least_thrust_n"] == pytest.approx(0.526, abs=0.005)
    assert least["check"] == "pass" and least["enough"] is False
    assert least["own_thrust_n"] == pytest.approx(0.245, abs=0.001)
    path = least["path"]
    assert path["frame"] == "rotating" and any(path["engine_on"])


def test_without_a_least_thrust_the_electric_engine_says_what_to_try() -> None:
    from orbitect.apps.documents import error_details
    from orbitect.apps.missions import _electric_failed

    failed = _electric_failed(Mission(engine="electric"), NoTrajectoryError("x"), None)
    said = str(failed)
    assert "pushes at most 0.245 N" in said
    assert "leaving at the best point" in said and "more power" in said
    assert error_details(failed) == {}
    assert error_details(ValueError("other")) == {}


def test_the_model_switch_reaches_the_problem_and_the_date_places_the_sun() -> None:
    plain = Mission().problem()
    assert type(plain.model.model).__name__ == "CR3BP"
    with_sun = Mission(model="sun", departure_utc="2027-01-01")
    assert type(with_sun.problem().model.model).__name__ == "BCR4BP"
    # The stages that lead to it are flown without the Sun.
    assert type(with_sun.problem(variant=False).model.model).__name__ == "CR3BP"
    assert type(with_sun.problem(sun=False).model.model).__name__ == "CR3BP"
    # The Sun's angle comes from the date: the Moon's mean elongation.
    assert with_sun.sun_angle_deg == pytest.approx(83.07, abs=0.01)
    week = Mission(model="sun", departure_utc="2027-01-08T00:00:00").sun_angle_deg
    assert week is not None
    # The Moon gains on the Sun by about 12.2 degrees a day, so the angle falls.
    assert (83.07 - week) % 360.0 == pytest.approx(7 * 12.19, abs=0.2)
    assert Mission().sun_angle_deg is None


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"model": "relativity"}, "no model named"),
        ({"departure_utc": "soon"}, "is not a date"),
    ],
)
def test_a_bad_model_or_date_is_refused_in_plain_words(changes: dict, words: str) -> None:
    with pytest.raises(MissionError, match=words):
        Mission(**changes)


@pytest.mark.slow
def test_the_escape_with_the_sun_on_a_date() -> None:
    # With the Sun at 83 degrees, near the fidelity page's 90-degree row (266.7
    # m/s in 53.3 days): one more solve, started from the answer without it.
    sun = fly(Mission(model="sun", departure_utc="2027-01-01"))
    assert sun.passed, sun.verdict
    assert type(sun.solution.problem.model.model).__name__ == "BCR4BP"
    assert sun.delta_v_ms == pytest.approx(267.5, abs=1.0)
    assert sun.duration_days == pytest.approx(51.6, abs=1.0)
    document = json.loads(json.dumps(solve_document(sun), allow_nan=False))
    assert document["model"]["id"] == "sun" and document["model"]["label"] == "With the Sun"
    assert document["model"]["sun_angle_deg"] == pytest.approx(83.07, abs=0.01)
    angles = document["model"]["sun"]["angle_deg"]
    assert len(angles) == len(document["model"]["sun"]["t_days"]) == len(sun.solution.t)
    # It turns backward in the rotating frame, once in 29.5 days.
    turned = angles[0] - angles[-1]
    assert turned == pytest.approx(360.0 * sun.duration_days / 29.53, rel=0.03)
    assert document["dates"] == {
        "scale": "UTC",
        "marked_start_utc": "2027-01-01T00:00:00",
        "departure_utc": "2027-01-01T00:00:00",
    }


def test_the_tanks_are_a_limit_whenever_the_mass_is_carried() -> None:
    names = lambda problem: [c.name for c in problem.terminal]  # noqa: E731
    assert "Propellant on board" in names(Mission(track_mass=True).problem())
    assert "Propellant on board" not in names(Mission().problem())
    assert "Propellant on board" not in names(Mission(track_mass=True).problem(tank=False))
    small = Mission(track_mass=True, vehicle=Vehicle(propellant_on_board_kg=50.0)).problem()
    assert small.terminal[-1].lower == pytest.approx(0.95)
    with pytest.raises(MissionError, match="only when the mass is carried"):
        Mission().problem(tank=True)


def test_the_solver_keeps_to_the_tanks_and_says_so_when_none_fits() -> None:
    # With its mass carried the reference vehicle needs 102.9 kg; 95 kg cannot do it,
    # and the page says so instead of returning a flight that overspends.
    with pytest.raises(NoTrajectoryError) as caught:
        fly(Mission(track_mass=True, vehicle=Vehicle(propellant_on_board_kg=95.0)))
    assert "within the 95.0 kg of propellant on board" in str(caught.value)


@pytest.mark.slow
def test_the_fastest_flight_the_tanks_allow_prices_the_tanks() -> None:
    # Without the limit the fastest flight burns 707 kg. With the mass carried it
    # uses the 200 kg exactly, and the tanks are its binding limit, priced in days
    # per kg: what one more kg would save.
    fastest = fly(Mission(track_mass=True, minimize="time"))
    assert fastest.passed, fastest.verdict
    assert fastest.propellant_kg == pytest.approx(200.0, abs=1e-3)
    assert fastest.duration_days == pytest.approx(23.3, abs=0.2)
    assert fastest.delta_v_ms == pytest.approx(531.1, abs=1.0)
    assert fastest.optimality is not None
    tank = fastest.optimality.price("Propellant on board")
    assert tank.active == "at the end" and tank.unit == "days per kg"
    assert tank.value == pytest.approx(0.0757, abs=0.002)
    document = solve_document(fastest)
    assert document["propellant"]["enforced"] and document["propellant"]["passed"]
    assert document["propellant"]["effective_exhaust_velocity_ms"] < 3000.0


@pytest.mark.slow
def test_a_high_thrust_electric_engine_flies_gently_and_keeps_to_its_tanks() -> None:
    # 3 kW at 60 percent, down to 250 s and up to 1.41 N, from the marked start:
    # about 70 kg against 102.9 kg for 1 N thrusters at 3,000 m/s. It fires from
    # 260 s to about 12,000 s, which no single real engine does, and the page
    # prints that range beside the result.
    wide = Vehicle(thrust_n=1.4142, isp_min_s=250.0, isp_max_s=15_000.0)
    electric = fly(Mission(engine="electric", vehicle=wide))
    assert electric.passed, electric.verdict
    assert electric.propellant_kg == pytest.approx(70.0, abs=0.5)
    assert electric.delta_v_ms == pytest.approx(254.1, abs=2.0)
    # The thrust energy barely changes with the flight time near its optimum, so
    # machines land 65 to 78 days out for the same propellant and delta-v; the
    # time only has to be within the limits.
    assert 30.0 < electric.duration_days <= 120.0
    assert electric.isp_range_s is not None
    low, high = electric.isp_range_s
    # The lowest is the thrust cap's; where the gentlest arcs fall varies by
    # machine on this nearly flat optimum (8,100 to 12,000 s seen), so the
    # highest only has to sit inside the band, well above the lowest.
    assert low == pytest.approx(259.6, abs=2.0)
    assert 10.0 * low < high <= 1.01 * wide.isp_max_s
    document = json.loads(json.dumps(solve_document(electric), allow_nan=False))
    tanks = document["propellant"]
    assert tanks["follows"] == "mass" and tanks["enforced"] and tanks["isp_in_band"]
    assert tanks["effective_exhaust_velocity_ms"] == pytest.approx(3502.0, rel=0.02)
    assert document["control"]["limit_type"] == "magnitude"
    assert document["request"]["vehicle"]["power_w"] == 3000.0
    assert any(price["name"] == "Propellant on board" for price in document["prices"])
    # The same flight for an engine that cannot fire above 3,000 s fails plainly:
    # it would have to throttle below its 0.122 N.
    narrow = replace(electric.mission, vehicle=replace(wide, isp_max_s=3000.0))
    checked = replace(electric, mission=narrow)
    assert not checked.isp_in_band and not checked.passed
    assert "cannot throttle that low" in checked.verdict
    assert "0.122 N at 3,000 s" in checked.verdict


@pytest.mark.parametrize("efficiency", [0.0, -0.1, 1.2, math.nan])
def test_the_share_of_power_reaching_the_jet_is_a_fraction(efficiency: float) -> None:
    with pytest.raises(MissionError, match="reaches the jet"):
        Vehicle(efficiency=efficiency)
    with pytest.raises(MissionError, match="Electrical power"):
        Vehicle(power_w=0.0)


def test_instant_burns_are_the_floor_for_leaving_at_once() -> None:
    instant = fly(Mission(engine="instant"))
    assert instant.passed
    assert instant.delta_v_ms == pytest.approx(163.6, abs=0.3)
    # One engine's propellant follows the delta-v.
    assert instant.spent_ms == instant.delta_v_ms
    assert instant.propellant_kg == pytest.approx(53.1, abs=0.2)
    assert instant.solution.summary()["burns"]
    # Its thrust energy is infinite; the document carries it as null, strict JSON.
    document = solve_document(instant)
    assert (
        json.loads(json.dumps(document, allow_nan=False))["measures"]["thrust_energy_m2s3"] is None
    )
    assert document["propellant"]["follows"] == "delta_v"


def test_a_flight_that_needs_more_propellant_than_is_on_board_fails(
    result: MissionResult,
) -> None:
    assert result.enough_propellant
    assert result.propellant_left_kg == pytest.approx(200.0 - result.propellant_kg)
    short = replace(result, mission=Mission(vehicle=Vehicle(propellant_on_board_kg=50.0)))
    assert not short.enough_propellant and not short.passed
    assert short.propellant_left_kg == pytest.approx(50.0 - result.propellant_kg)
    assert short.verdict.startswith("The flight needs 106.")
    assert "more than the 50.0 kg on board" in short.verdict


@pytest.mark.parametrize("on_board", [0.0, 1000.0, 1500.0])
def test_the_propellant_on_board_must_fit_in_the_spacecraft(on_board: float) -> None:
    with pytest.raises(MissionError):
        Vehicle(propellant_on_board_kg=on_board)


def test_the_exhaust_velocity_reads_as_a_specific_impulse() -> None:
    assert Vehicle().specific_impulse_s == pytest.approx(305.9, abs=0.1)


def test_carrying_the_mass_burns_what_the_dynamics_say() -> None:
    lighter = fly(Mission(track_mass=True))
    assert lighter.passed
    fraction = lighter.solution.summary()["propellant_fraction"]
    assert lighter.propellant_kg == pytest.approx(1000.0 * fraction)
    assert lighter.propellant_kg == pytest.approx(102.9, abs=0.3)
    assert lighter.delta_v_ms == pytest.approx(244.0, abs=0.5)


def test_result_carries_the_pontryagin_report_and_prices(result: MissionResult) -> None:
    optimality = result.optimality
    assert optimality is not None and optimality.passed, str(optimality)
    assert optimality["Thrust law"].passed and optimality["Costate equation"].passed
    # Escape page: the keepout sphere costs 0.0070 m/s per km of radius.
    keepout = optimality.price("Lunar keepout")
    assert keepout.unit == "m/s per km" and keepout.value == pytest.approx(0.0070, abs=2e-4)
    assert optimality.price("Earth surface").value == 0.0


def test_verdict_separates_flyable_from_optimal(result: MissionResult) -> None:
    from dataclasses import replace

    from orbitect.verify.feasibility import Check

    # Feasible, but one Pontryagin check fails: flyable, not shown to be optimal.
    bad_row = Check("Thrust law", "<= 1e-02", 0.5, False)
    doubtful = replace(
        result,
        optimality=replace(result.optimality, checks=(bad_row,)),  # type: ignore[type-var]
    )
    assert doubtful.feasible and doubtful.locally_optimal is False and not doubtful.passed
    assert doubtful.verdict == (
        "The trajectory can be flown, but is not shown to be a local optimum"
    )
    # No optimality check at all: the answer stands on feasibility alone.
    unchecked = replace(result, optimality=None)
    assert unchecked.passed and unchecked.locally_optimal is None
    assert unchecked.verdict == "The trajectory can be flown"
    # Not feasible: nothing else matters.
    broken = replace(
        result, report=replace(result.report, checks=(Check("Broken", "<= 1", 2.0, False),))
    )
    assert not broken.feasible and not broken.passed
    assert broken.verdict == "The trajectory did not pass its feasibility checks"


def test_progress_tells_the_story_in_order(updates: list[Progress], result: MissionResult) -> None:
    stages = [update.stage for update in updates]
    # One search, the optimization passes, then the two checks, the coasts and
    # the stops, the flight in the full ephemeris when the extra is there, and
    # the low-energy baseline.
    checks = [
        "Flying it through the propagator to check",
        "Checking it against the conditions for a local optimum",
        "Coasting on for ten years, with the Sun and without",
        "Stopping the engine early, to see what leaving needs",
    ]
    if ephemeris_available():
        checks.append("Flying it again in the full ephemeris")
    # Then the low-energy baseline beside the answer.
    checks.append("Looking for the smallest burn that gets there by coasting")
    last = len(checks)
    assert stages[0] == "guess" and stages[-last:] == ["verify"] * last
    assert stages[1:-last] == ["optimize"] * (len(stages) - last - 1)
    assert [update.message for update in updates[-last:]] == checks
    refinements = [update for update in updates if update.nodes is not None]
    assert len(refinements) >= 2
    assert refinements[-1].delta_v_ms == pytest.approx(result.delta_v_ms)
    assert refinements[-1].nodes == result.solution.t.size
    assert "m/s on" in refinements[-1].message


def test_leave_and_stay_out_seals_the_corridor(result: MissionResult) -> None:
    updates: list[Progress] = []
    mission = Mission(destination="leave_and_stay_out", max_days=60.0)
    sealed = fly(mission, progress=updates.append)
    assert sealed.passed, str(sealed.report)
    assert sealed.report["Final Jacobi constant"].passed
    # Sealing costs extra: a second, small burn. The sealed reference adds 19 m/s.
    extra = sealed.delta_v_ms - result.delta_v_ms
    assert 10.0 < extra < 30.0
    # On the flown end state the Jacobi constant clears L2's by the 0.001 margin.
    cr3bp = CR3BP(mission.problem().scales.mu)
    c_l2 = cr3bp.jacobi_constant([*cr3bp.lagrange_points()[1], 0.0, 0.0, 0.0])
    assert cr3bp.jacobi_constant(sealed.report.x[-1]) >= c_l2 + 1e-3 - 1e-6
    assert "Adding the burn that seals the way back" in [u.message for u in updates]


def test_free_departure_leaves_early_and_saves_delta_v(result: MissionResult) -> None:
    updates: list[Progress] = []
    freed = fly(Mission(free_departure=True), progress=updates.append)
    assert freed.passed, str(freed.report)
    # Escape page: 156.9 m/s from a free start against 264.6 m/s from apolune,
    # leaving as early as the keep-out zone allows.
    assert freed.delta_v_ms == pytest.approx(156.9, rel=0.01)
    assert freed.delta_v_ms < 0.65 * result.delta_v_ms
    assert freed.departure_days == pytest.approx(-1.31, abs=0.02)
    assert result.departure_days == 0.0
    assert "Choosing where on the orbit to leave from" in [u.message for u in updates]
    # The flown path starts on the orbit, at the solver's chosen point, not at apolune.
    start = freed.mission.problem().start_state(freed.solution.departure_phase)
    np.testing.assert_allclose(freed.report.x[0], start, atol=1e-9)
    assert np.linalg.norm(freed.report.x[0, :3] - result.report.x[0, :3]) > 0.01


def test_time_limit_stops_the_solve() -> None:
    with pytest.raises(TimeLimitError) as caught:
        fly(Mission(), time_limit_s=0.0)
    assert caught.value.code == "time_limit"
    assert "0 seconds" in caught.value.message


def test_time_limit_reaches_into_a_running_optimization() -> None:
    # The butterfly orbit's solve runs for minutes on a refined mesh. The limit
    # must stop it inside the optimizer, not wait for a refinement pass to end.
    import time

    began = time.monotonic()
    with pytest.raises(TimeLimitError) as caught:
        fly(Mission(start="butterfly_northern"), time_limit_s=8.0)
    assert caught.value.code == "time_limit"
    assert "8 seconds" in caught.value.message
    # Shooting, which is not interrupted, takes about 3 s of this.
    assert time.monotonic() - began < 30.0


def test_no_trajectory_is_reported_in_plain_words() -> None:
    # A thousandth of the thrust cannot leave within the allowed flight.
    weak = Mission(vehicle=Vehicle(thrust_n=1e-3), max_days=10.0)
    with pytest.raises(NoTrajectoryError) as caught:
        fly(weak)
    assert caught.value.code == "no_trajectory"
    assert caught.value.message.startswith("No trajectory was found.")


def test_stops_start_from_the_flown_state(result: MissionResult) -> None:
    # Each stop is the flown trajectory at that day, coasted on: its first
    # stored state is the flight's own, so the coast picks up where it stopped.
    report = result.report
    scales = result.solution.problem.scales
    days = np.asarray(units.time_to_days(report.t - report.t[0], scales))
    assert len(result.stops) == STOP_COUNT
    for stop in result.stops:
        index = int(np.argmin(np.abs(days - stop.day)))
        flown = np.asarray(report.x[index, :3])
        for coast in stop.coasts:
            first = coast.report.rows()[0]
            assert first["t_days"] == pytest.approx(0.0, abs=1e-9)
            assert np.allclose(first["position_km"], units.length_to_km(flown, scales), atol=1.0)


def test_without_the_extra_there_is_no_ephemeris_flight(
    result: MissionResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitect.apps.missions as missions

    monkeypatch.setattr(missions, "ephemeris_available", lambda: False)
    assert missions.ephemeris_check(result.mission, result.solution) is None
    document = solve_document(replace(result, ephemeris=None))["ephemeris"]
    assert document["available"] is False and document["coast"] is None
    assert document["note"].endswith('pip install "orbitect[ephemeris]".')


@pytest.mark.network
def test_the_reference_escape_flown_again_in_the_full_ephemeris(result: MissionResult) -> None:
    # Needs the optional extra, which CI's network job installs. On 1 Jan 2027
    # the ending stays away for ten years in the real system, as with the Sun.
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    check = result.ephemeris
    assert check is not None
    coast = check.coast
    assert coast.model == "ephemeris" and coast.report.passed
    assert coast.report.verdict.startswith("Stays away for 10.0 years")
    # Turned back into the rotating frame, it starts where the flight ended.
    end = units.length_to_km(np.asarray(result.solution.x[-1, :3]))
    assert coast.rotating_km is not None
    assert np.allclose(coast.rotating_km[0], end, atol=1.0)
    # The reference halo passes 2,600 km from the Moon's center: the Moon's
    # measured gravity is checked, and it stays above the surface.
    field = check.moon_field
    assert field is not None and field.passed and field.field_degree == 20
    assert field.lowest_altitude_km > 0.0 and 10.0 < field.drift_km < 5000.0
    document = solve_document(result)["ephemeris"]
    assert document["available"] and document["coast"]["model"] == "ephemeris"
    assert document["coast"]["path"]["frame"] == "rotating"
    assert set(document["moon_field"]) == {
        "passed",
        "verdict",
        "days",
        "degree",
        "lowest_altitude_km",
        "drift_km",
        "orientation",
        "field",
    }
    assert document["moon_field"]["field"] == "GRGM1200A"
    assert "about 100 m" in document["moon_field"]["orientation"]


@pytest.mark.network
def test_a_start_far_from_the_moon_has_no_field_check() -> None:
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    from orbitect.apps.missions import moon_field_check

    assert moon_field_check(Mission(start="distant_retrograde")) is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"engine": "thrusters"}, "one engine that points anywhere"),
        ({"engine": "single", "destination": "leave_and_stay_out"}, "plain escape"),
        ({"engine": "single", "free_departure": True}, "plain escape"),
        ({"engine": "single", "model": "sun"}, "starts from the answer for the Earth"),
    ],
)
def test_solving_in_the_real_solar_system_is_refused_where_it_cannot_carry(
    settings: dict, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import orbitect.apps.missions as missions

    monkeypatch.setattr(missions, "ephemeris_available", lambda: True)
    with pytest.raises(MissionError, match=message):
        Mission(real_system=True, **settings)


def test_solving_in_the_real_solar_system_needs_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import orbitect.apps.missions as missions

    monkeypatch.setattr(missions, "ephemeris_available", lambda: False)
    with pytest.raises(MissionError, match='pip install "orbitect\\[ephemeris\\]"'):
        Mission(engine="single", real_system=True)


def test_a_real_system_solve_that_fails_says_why(result: MissionResult) -> None:
    from orbitect.apps.missions import RealSystem

    document = solve_document(replace(result, real_system=RealSystem(False, "Not solved: x.")))
    assert document["real_system"] == {"found": False, "note": "Not solved: x."}
    assert solve_document(result)["real_system"] is None
    assert document["request"]["options"]["real_system"] is False


@pytest.mark.slow
@pytest.mark.network
def test_the_escape_solved_again_in_the_real_solar_system() -> None:
    # About ten minutes, and needs the optional extra, which CI's network job
    # installs. On 1 Jan 2027 the one-engine escape needs 212.9 m/s in 49.3 days
    # in the real solar system, against 229.0 m/s in 39.9 days without it.
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    mission = Mission(
        engine="single", real_system=True, max_days=50.0, vehicle=Vehicle(thrust_n=2**0.5)
    )
    document = solve_document(fly(mission))
    assert document["summary"]["delta_v_ms"] == pytest.approx(229.0, abs=0.5)
    real = document["real_system"]
    assert real["found"] and real["passed"]
    assert real["delta_v_ms"] == pytest.approx(212.9, abs=2.0)
    assert real["flight_days"] <= 50.0 + 1e-6
    assert real["path"]["frame"] == "rotating" and len(real["path"]["position_km"]) > 50


def test_the_band_is_held_in_one_solve_at_its_top() -> None:
    # The engine's ceiling converges from far away: one solve at the band's top
    # (3,000 s), the floor left to the thrust where it is the thrust's own.
    vehicle = Vehicle(thrust_n=1.41, isp_min_s=260.0, isp_max_s=3000.0)
    rungs = Mission(engine="electric", hold_band=True, vehicle=vehicle).band_ladder()
    assert len(rungs) == 1 and rungs[0][0] == pytest.approx(3000.0 * 9.80665)
    assert rungs[0][1] is False  # its floor is the thrust's own
    # The default spacecraft's floor, 1,500 s, is above what its thrust allows: it applies.
    default = Mission(engine="electric", hold_band=True)
    assert default.vehicle.band_floor_ms == pytest.approx(1500.0 * 9.80665)
    assert default.band_ladder() == ((pytest.approx(3000.0 * 9.80665), True),)
    with pytest.raises(MissionError, match="Only the electric engine"):
        Mission(engine="single", hold_band=True)


def test_a_band_that_stops_short_says_so_beside_the_last_answer(result: MissionResult) -> None:
    from orbitect.apps.missions import BandHold

    band = BandHold(
        29420.0,
        ((8000.0, True, 70.7, False), (15000.0, True, 70.1, False), (20250.0, False, None, False)),
        15000.0,
        "Did not converge at 20,250 m/s. The answer shown is the last that did, held to "
        "15,000 m/s with the band's floor relaxed, short of the whole band up to 29,420 m/s.",
    )
    assert not band.held
    document = solve_document(replace(result, band=band))["band"]
    assert document["held"] is False and document["reached_ms"] == 15000.0
    assert [step["converged"] for step in document["steps"]] == [True, True, False]
    assert document["steps"][2]["propellant_kg"] is None
    assert document["steps"][0]["floor"] is False
    assert document["note"].startswith("Did not converge at 20,250 m/s")
    assert solve_document(result)["band"] is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"moon_field_degree": 5}, "degree 4, 8, 16"),
        ({"moon_field_degree": 4, "model": "sun"}, "not the Sun"),
        ({"moon_field_degree": 4, "engine": "electric", "hold_band": True}, "holds the band"),
    ],
)
def test_the_moons_measured_gravity_is_refused_where_it_cannot_be_added(
    settings: dict, message: str
) -> None:
    with pytest.raises(MissionError, match=message):
        Mission(**settings)


def test_the_moons_measured_gravity_poses_the_same_problem_in_a_lumpy_model() -> None:
    from orbitect.models.perturbations import Perturbed

    mission = Mission(moon_field_degree=4)
    lumpy = mission.problem(sun=False, tank=False, moon_field=True)
    assert isinstance(lumpy.model.model, Perturbed)
    assert not isinstance(mission.problem().model.model, Perturbed)
    with pytest.raises(MissionError, match="leaves the Moon's field out"):
        Mission().field_model()


def test_a_moon_field_solve_is_shown_beside_the_point_moon(result: MissionResult) -> None:
    from orbitect.apps.missions import MoonField, lowest_over_moon_km

    point = lowest_over_moon_km(result.solution)
    # The default escape stays about 60,000 km above the Moon.
    assert 55_000.0 < point < 65_000.0
    same = MoonField(
        4, True, "Solved.", point, result.solution, result.report, result.optimality, point
    )
    shown = solve_document(replace(result, moon_field=same))["moon_field"]
    assert shown["found"] and shown["same_route"] and shown["degree"] == 4
    assert shown["change_ms"] == 0.0 and shown["path"]["frame"] == "rotating"
    assert shown["point_moon"]["lowest_altitude_km"] == pytest.approx(point)
    moved = MoonField(
        4, True, "Solved.", 3262.0, result.solution, result.report, result.optimality, point
    )
    assert not solve_document(replace(result, moon_field=moved))["moon_field"]["same_route"]
    failed = MoonField(8, False, "Not solved: x.", point)
    assert solve_document(replace(result, moon_field=failed))["moon_field"] == {
        "found": False,
        "degree": 8,
        "note": "Not solved: x.",
        "point_moon": {"delta_v_ms": result.solution.delta_v_ms, "lowest_altitude_km": point},
    }
    assert solve_document(result)["moon_field"] is None


@pytest.mark.slow
def test_the_escape_solved_again_with_the_moons_measured_gravity() -> None:
    # About a minute. 62,000 km from the Moon its uneven gravity is all but
    # nothing: 264.5725 m/s either way, both reports passing.
    document = solve_document(fly(Mission(moon_field_degree=4)))
    field = document["moon_field"]
    assert field["found"] and field["passed"] and field["same_route"]
    assert field["delta_v_ms"] == pytest.approx(document["summary"]["delta_v_ms"], abs=0.01)
    assert document["request"]["options"]["moon_field_degree"] == 4


@pytest.mark.slow
def test_the_escape_holds_the_band_in_one_solve() -> None:
    # About five minutes. The engine's case (1.41 N, 1.8 W/kg of jet power, 60
    # days): the band's top, 29,420 m/s, in one solve, 70.07 kg as the ladder gave.
    vehicle = Vehicle(
        thrust_n=1.41, isp_min_s=260.0, isp_max_s=3000.0, power_w=1800.0, efficiency=1.0
    )
    result = fly(Mission(engine="electric", hold_band=True, vehicle=vehicle, max_days=60.0))
    assert result.band is not None and result.band.held
    assert len(result.band.steps) == 1
    assert result.band.steps[0][2] == pytest.approx(70.07, abs=0.05)


@pytest.mark.parametrize(
    "settings",
    [{"engine": "thrusters"}, {"engine": "electric"}, {"engine": "single", "model": "sun"}],
)
def test_an_engine_that_cannot_throttle_is_refused_where_it_does_not_apply(
    settings: dict,
) -> None:
    with pytest.raises(MissionError, match="one engine that points anywhere"):
        Mission(on_off=True, **settings)


def test_an_on_off_solve_that_fails_says_why(result: MissionResult) -> None:
    from orbitect.apps.missions import OnOff

    document = solve_document(replace(result, on_off=OnOff(None, "Not solved on or off: x.")))
    assert document["on_off"] == {
        "found": False,
        "note": "Not solved on or off: x.",
        "throttled_delta_v_ms": result.solution.delta_v_ms,
    }
    assert solve_document(result)["on_off"] is None


@pytest.mark.slow
def test_the_escape_with_an_engine_only_on_or_off() -> None:
    # About three minutes. The throttled escape at 1.41 N already burns and then
    # coasts, so on or off it is the same flight: one switch, the same delta-v.
    mission = Mission(
        engine="single", max_days=50.0, vehicle=Vehicle(thrust_n=2**0.5), on_off=True
    )
    document = solve_document(fly(mission))
    switched = document["on_off"]
    assert switched["found"] and switched["passed"]
    assert switched["switches"] == 1 and switched["phases"][0]["engine_on"]
    assert switched["delta_v_ms"] == pytest.approx(document["summary"]["delta_v_ms"], abs=0.1)
    assert switched["burn_days"] == pytest.approx(1.87, abs=0.05)
    path = switched["path"]
    assert path["frame"] == "rotating" and len(path["engine_on"]) == len(path["t_days"])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"engine": "electric"}, "thrusters or one engine"),
        ({"model": "sun"}, "thrusters or one engine"),
        (
            {
                "robust_thrust_pct": 0.0,
                "robust_pointing_deg": 0.0,
                "robust_delay_hours": 0.0,
                "robust_outage_hours": 0.0,
            },
            "at least one error",
        ),
        ({"robust_delay_hours": -1.0}, "zero or more"),
        ({"robust_thrust_pct": 50.0}, "within 20 percent"),
    ],
)
def test_a_robust_plan_is_refused_where_it_cannot_be_found(settings: dict, message: str) -> None:
    with pytest.raises(MissionError, match=message):
        Mission(robust=True, **settings)


def test_a_robust_plan_that_is_not_found_says_why(result: MissionResult) -> None:
    from orbitect.apps.missions import RobustPlan

    shown = solve_document(replace(result, robust=RobustPlan(None, "No robust plan: x.")))
    assert shown["robust"] == {
        "found": False,
        "note": "No robust plan: x.",
        "spread": {
            "thrust_pct": 1.0,
            "pointing_deg": 0.5,
            "delay_hours": 1.0,
            "outage_hours": 0.0,
        },
    }
    assert solve_document(result)["robust"] is None


@pytest.mark.slow
def test_the_escape_made_robust() -> None:
    # About five minutes. The engine's figures: 112 of 112 test cases against 5,
    # for 7.1 percent more effort, 274.5 m/s in 46.7 days.
    robust = solve_document(fly(Mission(robust=True)))["robust"]
    assert robust["found"] and robust["passed"]
    summary = robust["summary"]
    assert summary["robust_cases_passed"] == summary["test_cases"] == 112
    assert summary["nominal_cases_passed"] == 5
    assert summary["price_percent"] == pytest.approx(7.1, abs=0.2)
    assert robust["plan_path"]["frame"] == "rotating"
    assert sum(1 for case in robust["cases"] if case["path"]) == 24
