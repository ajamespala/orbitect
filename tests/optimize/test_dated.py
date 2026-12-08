"""Carrying a rotating-frame problem into a dated model, with constraints that read the clock."""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.ephemeris import CircularTrack, EphemerisModel, PointMass
from orbitect.models.extended import Extended
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Cost, Guess, Problem
from orbitect.optimize.dated import beyond_barycenter, carry_problem, outside_body
from orbitect.verify.benchmarks import escape_problem

MU = EARTH_MOON.mu
# The Earth at the center and the Moon on a circle: the CR3BP in inertial dress.
CIRCLE = EphemerisModel(
    center=PointMass("EARTH", 1.0 - MU),
    others=(PointMass("MOON", MU, CircularTrack(radius=1.0, rate=1.0)),),
)


def moon_at(t: float) -> np.ndarray:
    return np.array([math.cos(t), math.sin(t), 0.0])


def test_a_keepout_follows_the_moon_along_its_track() -> None:
    keepout = outside_body(CIRCLE, "MOON", 62112.0)
    radius = float(units.length_to_nd(62112.0))
    for t in (0.0, 0.7, 2.0):
        on_edge = moon_at(t) + np.array([0.0, 0.0, radius])
        state = np.concatenate([on_edge, np.zeros(3), [t]])
        assert keepout.value(state) == pytest.approx(0.0, abs=1e-12)
        inside = np.concatenate([moon_at(t), np.zeros(3), [t]])
        assert keepout.value(inside) < 0.0
    # The same place is clear once the Moon has moved on.
    state = np.concatenate([moon_at(0.0), np.zeros(3), [1.0]])
    assert keepout.value(state) > 0.0
    # The central body does not move.
    earth = outside_body(CIRCLE, "EARTH", 6378.0)
    assert earth.value(np.concatenate([[1.0, 0.0, 0.0], np.zeros(3), [5.0]])) > 0.0


def test_the_barycenter_moves_with_the_moon() -> None:
    far = beyond_barycenter(CIRCLE, 1.5e6)
    radius = float(units.length_to_nd(1.5e6))
    for t in (0.0, 1.3):
        center = MU * moon_at(t)
        edge = center + np.array([radius, 0.0, 0.0])
        state = np.concatenate([edge, np.zeros(3), [t]])
        assert far.value(state) == pytest.approx(0.0, abs=1e-9)


def test_the_start_and_the_guess_carry_over_exactly_on_the_circle() -> None:
    problem = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    t = np.linspace(0.0, 2.0, 9)
    rotating = np.tile(problem.x0, (9, 1))
    thrust = np.tile([1e-4, -2e-4, 5e-5], (9, 1))
    carried, guess = carry_problem(
        problem, CIRCLE, Guess(t, rotating, thrust), units_convention="fixed"
    )
    assert isinstance(carried.model, Extended) and carried.model.clock
    assert carried.model.state_dim == 7
    # The start: the rotating state seen from the Earth, inertial axes.
    expected = CIRCLE.from_rotating(problem.x0, 0.0, units="fixed")
    assert carried.x0[:6] == pytest.approx(expected, abs=1e-12)
    assert carried.x0[6] == 0.0
    # On the circle the frame turns at one: the thrust turns with it, same size.
    for k, time in enumerate(t):
        c, s = math.cos(time), math.sin(time)
        turned = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ thrust[k]
        assert guess.u[k] == pytest.approx(turned, abs=1e-15)
    assert guess.x[:, 6] == pytest.approx(t)
    # The thrust limits and the flight-time window carry over unchanged on a circle.
    assert carried.control_norm_max == problem.control_norm_max
    assert carried.tf_bounds == pytest.approx(problem.tf_bounds)


def test_what_does_not_carry_is_refused() -> None:
    problem = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3)
    guess = Guess(np.array([0.0, 1.0]), np.tile(problem.x0, (2, 1)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="departure"):
        carry_problem(escape_problem(free_departure=True), CIRCLE, guess)
    fixed_end = Problem(
        model=AccelerationControl(CR3BP(MU)),
        x0=problem.x0,
        xf=problem.x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=-np.ones(3),
        control_upper=np.ones(3),
        tf_bounds=(1.0, 1.0),
    )
    with pytest.raises(ValueError, match="final state"):
        carry_problem(fixed_end, CIRCLE, guess)


@pytest.mark.slow
def test_on_the_circle_the_carried_escape_is_the_cr3bp_escape() -> None:
    # One engine, 1.41 mm/s^2, keepout sphere, 50 days: 229.0 m/s in the CR3BP.
    # Carried into the Earth-centered model with the Moon on a circle, with the
    # keepout and the end condition rebuilt on the clock, it is the same flight.
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.verify.feasibility import feasibility_report
    from orbitect.verify.pontryagin import pontryagin_report

    rotating = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    per_axis = escape_problem(max_days=50.0)
    cr3bp = solve(rotating, solve(per_axis, burn_coast_guess(per_axis)).as_guess())
    assert cr3bp.success
    path = (outside_body(CIRCLE, "MOON", 62112.0), outside_body(CIRCLE, "EARTH", 6478.0))
    terminal = (beyond_barycenter(CIRCLE, 1.5e6),)
    problem, guess = carry_problem(
        rotating, CIRCLE, cr3bp, path=path, terminal=terminal, units_convention="fixed"
    )
    dated = solve(problem, guess)
    assert dated.success, dated.status
    assert dated.delta_v_ms == pytest.approx(cr3bp.delta_v_ms, abs=0.1)
    assert dated.duration_days == pytest.approx(cr3bp.duration_days, abs=0.1)
    assert feasibility_report(dated).passed
    report = pontryagin_report(dated)
    assert report.passed, str(report)


def test_the_constraints_take_many_states_at_once() -> None:
    # The flown check evaluates a constraint on arrays of states: the clock is then
    # an array of times, one per state.
    keepout = outside_body(CIRCLE, "MOON", 62112.0)
    times = np.array([0.0, 0.5, 1.0])
    states = np.column_stack([np.ones((3, 3)), np.zeros((3, 3)), times])
    values = np.asarray(keepout.value(states), dtype=float)
    single = np.array([float(keepout.value(row)) for row in states])
    np.testing.assert_allclose(values, single, rtol=1e-12)


def test_margins_are_distances_in_km_as_for_the_rotating_spheres() -> None:
    keepout = outside_body(CIRCLE, "MOON", 62112.0)
    radius = float(units.length_to_nd(62112.0))
    away = moon_at(0.4) + np.array([0.0, 0.0, radius + float(units.length_to_nd(100.0))])
    state = np.concatenate([away, np.zeros(3), [0.4]])
    assert keepout.margin(state) == pytest.approx(100.0, rel=1e-9)
    assert keepout.margin_unit == "km" and keepout.tolerance == pytest.approx(
        1e-6 * EARTH_MOON.LU_km
    )
    far = beyond_barycenter(CIRCLE, 1.5e6)
    out = MU * moon_at(1.1) + np.array([0.0, float(units.length_to_nd(1.5e6 + 50.0)), 0.0])
    assert far.margin(np.concatenate([out, np.zeros(3), [1.1]])) == pytest.approx(50.0, rel=1e-6)
    earth = outside_body(CIRCLE, "EARTH", 6378.0)
    many = np.column_stack([np.full((2, 3), 0.1), np.zeros((2, 3)), [0.0, 1.0]])
    assert earth.margin(many).shape == (2,)


@pytest.mark.slow
@pytest.mark.network
def test_the_escape_carried_into_de440_passes_both_reports() -> None:
    # The CR3BP's one-engine escape, carried to 15 January 2027 in the real
    # Earth, Moon and Sun, seeded from its CR3BP answer. The Sun and the Moon's
    # real orbit cost about 23 m/s more here.
    pytest.importorskip("spiceypy")
    from orbitect.core.time import Epoch
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.verify.feasibility import feasibility_report
    from orbitect.verify.pontryagin import pontryagin_report

    rotating = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    per_axis = escape_problem(max_days=50.0)
    cr3bp = solve(rotating, solve(per_axis, burn_coast_guess(per_axis)).as_guess())
    model = EphemerisModel.from_spice(Epoch.from_utc("2027-01-15"), days=70.0)
    path = (outside_body(model, "MOON", 62112.0), outside_body(model, "EARTH", 6478.0))
    problem, guess = carry_problem(
        rotating, model, cr3bp, path=path, terminal=(beyond_barycenter(model, 1.5e6),)
    )
    dated = solve(problem, guess)
    assert dated.success, dated.status
    assert dated.delta_v_ms == pytest.approx(252.2, abs=1.0)
    assert feasibility_report(dated).passed
    report = pontryagin_report(dated)
    assert report.passed, str(report)


def test_a_dated_answer_comes_back_to_the_rotating_frame_as_it_went() -> None:
    from orbitect.optimize.dated import to_rotating_guess

    problem = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    t = np.linspace(0.0, 2.0, 7)
    rotating = np.tile(problem.x0, (7, 1)) + 1e-3 * np.arange(7)[:, None]
    thrust = np.tile([1e-4, -2e-4, 5e-5], (7, 1))
    _, carried = carry_problem(
        problem, CIRCLE, Guess(t, rotating, thrust), units_convention="fixed"
    )
    back = to_rotating_guess(carried, CIRCLE, units_convention="fixed")
    assert back.t == pytest.approx(t)
    np.testing.assert_allclose(back.x, rotating, atol=1e-12)
    np.testing.assert_allclose(back.u, thrust, atol=1e-16)


@pytest.mark.slow
def test_a_sweep_over_dates_seeds_each_from_its_neighbour() -> None:
    # On the circle every date is the same problem: the sweep must give the
    # same answer each time, the later ones started from their neighbour.
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.optimize.dated import departure_sweep

    rotating = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    per_axis = escape_problem(max_days=50.0)
    cr3bp = solve(rotating, solve(per_axis, burn_coast_guess(per_axis)).as_guess())

    def build(date: str):  # type: ignore[no-untyped-def]
        path = (outside_body(CIRCLE, "MOON", 62112.0), outside_body(CIRCLE, "EARTH", 6478.0))
        return CIRCLE, path, (beyond_barycenter(CIRCLE, 1.5e6),)

    told = []
    sweep = departure_sweep(
        rotating, cr3bp, ["first", "second"], build, units_convention="fixed", progress=told.append
    )
    rows = sweep.rows()
    assert [row["seeded_from"] for row in rows] == ["CR3BP", "neighbour"]
    for row in rows:
        assert row["converged"] and row["flown"] and row["optimal"]
        assert row["delta_v_ms"] == pytest.approx(cr3bp.delta_v_ms, abs=0.1)
        assert abs(row["change_ms"]) < 0.1
    summary = sweep.summary()
    assert summary["check"] == "pass" and summary["spread_ms"] < 0.1
    assert [update.done for update in told] == [1, 2]


def test_walking_back_halves_a_step_that_fails_and_repeats_one_that_works() -> None:
    from orbitect.optimize.dated import _walk_back

    # A solve reaches at most two days back, and 21 January only from the day after.
    tried: list[tuple[str, str]] = []

    def attempt(date: str, start: str) -> bool:
        tried.append((date, start))
        gap = int(start[-2:]) - int(date[-2:])
        return gap <= 2 and (date != "2027-01-21" or gap == 1)

    reached, by_way_of = _walk_back("2027-01-21", "2027-01-25", attempt, 6)
    assert reached
    assert by_way_of == ["2027-01-23", "2027-01-22"]
    assert tried == [
        ("2027-01-21", "2027-01-25"),  # all the way: too far
        ("2027-01-23", "2027-01-25"),  # half the way: reached
        ("2027-01-21", "2027-01-23"),  # the same step again: too far for this date
        ("2027-01-22", "2027-01-23"),  # one day
        ("2027-01-21", "2027-01-22"),  # and one more
    ]
    # With too few solves allowed it stops, and says what it passed through.
    assert _walk_back("2027-01-21", "2027-01-25", attempt, 3) == (False, ["2027-01-23"])
    # A one-day step that fails ends it.
    assert _walk_back("2027-01-24", "2027-01-25", lambda date, start: False, 6) == (False, [])
    # Labels that are not dates get the one step.
    labels: list[tuple[str, str]] = []
    assert _walk_back("first", "second", lambda d, s: labels.append((d, s)) is None, 6) == (
        True,
        [],
    )
    assert labels == [("first", "second")]
    assert _walk_back("first", "second", lambda d, s: True, 0) == (False, [])


@pytest.mark.slow
def test_a_date_missed_going_forward_is_filled_in_from_the_date_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On the circle every date is the same problem. The second date's two
    # solves are made to fail; it must come back from the third date's answer.
    import dataclasses

    import orbitect.optimize.refine as refine
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.optimize.dated import departure_sweep

    rotating = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    per_axis = escape_problem(max_days=50.0)
    cr3bp = solve(rotating, solve(per_axis, burn_coast_guess(per_axis)).as_guess())

    def build(date: str):  # type: ignore[no-untyped-def]
        path = (outside_body(CIRCLE, "MOON", 62112.0), outside_body(CIRCLE, "EARTH", 6478.0))
        return CIRCLE, path, (beyond_barycenter(CIRCLE, 1.5e6),)

    real, calls = refine.solve, []

    def flaky(problem, guess, **settings):  # type: ignore[no-untyped-def]
        calls.append(len(calls) + 1)
        answer = real(problem, guess, **settings)
        if calls[-1] in (2, 3):
            return dataclasses.replace(answer, success=False, status="made to fail")
        return answer

    monkeypatch.setattr(refine, "solve", flaky)
    sweep = departure_sweep(
        rotating, cr3bp, ["first", "second", "third"], build, units_convention="fixed"
    )
    rows = sweep.rows()
    assert [row["seeded_from"] for row in rows] == ["CR3BP", "later neighbour", "neighbour"]
    assert len(calls) == 5
    for row in rows:
        assert row["converged"] and row["flown"] and row["optimal"]
        assert row["delta_v_ms"] == pytest.approx(cr3bp.delta_v_ms, abs=0.1)
    assert sweep.summary()["check"] == "pass"
    # With no filling the date stays missed.
    calls.clear()
    bare = departure_sweep(
        rotating, cr3bp, ["first", "second"], build, units_convention="fixed", fill=0
    )
    assert [row["converged"] for row in bare.rows()] == [True, False]


@pytest.mark.slow
def test_a_date_reached_from_neither_side_is_solved_with_the_thrust_eased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The second date fails going forward and from the date after. With a
    # stronger engine first and then its own, it is reached, and says how.
    import dataclasses

    import orbitect.optimize.refine as refine
    from orbitect.optimize import burn_coast_guess, solve
    from orbitect.optimize.dated import departure_sweep

    rotating = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, max_days=50.0)
    per_axis = escape_problem(max_days=50.0)
    cr3bp = solve(rotating, solve(per_axis, burn_coast_guess(per_axis)).as_guess())

    def build(date: str):  # type: ignore[no-untyped-def]
        path = (outside_body(CIRCLE, "MOON", 62112.0), outside_body(CIRCLE, "EARTH", 6478.0))
        return CIRCLE, path, (beyond_barycenter(CIRCLE, 1.5e6),)

    real, limits = refine.solve, []

    def flaky(problem, guess, **settings):  # type: ignore[no-untyped-def]
        limits.append(float(problem.control_norm_max))
        answer = real(problem, guess, **settings)
        if len(limits) in (2, 3, 5):
            return dataclasses.replace(answer, success=False, status="made to fail")
        return answer

    monkeypatch.setattr(refine, "solve", flaky)
    sweep = departure_sweep(
        rotating,
        cr3bp,
        ["first", "second", "third"],
        build,
        units_convention="fixed",
        ease=(1.2,),
    )
    rows = sweep.rows()
    assert rows[1]["seeded_from"] == "first, with the thrust eased from 1.2 times its own"
    own = float(rotating.control_norm_max)
    # Five solves as posed, one with the stronger engine, and the last as posed.
    assert limits[:5] == pytest.approx([own] * 5)
    assert limits[5:] == pytest.approx([1.2 * own, own])
    for row in rows:
        assert row["converged"] and row["flown"] and row["optimal"]
        assert row["delta_v_ms"] == pytest.approx(cr3bp.delta_v_ms, abs=0.1)
