"""The smallest thrust that can fly a problem: the thrust level chosen by the solver."""

import math

import numpy as np
import pytest

from orbitect.apps.least_thrust import LeastThrust, least_thrust, least_thrust_problem
from orbitect.core import units
from orbitect.models.thrust import ImpulsiveControl, PowerLimitedThrust, ThrustWithMass
from orbitect.optimize import Cost, Guess, Problem, burn_coast_guess, solve
from orbitect.verify.benchmarks import escape_problem

from toy_models import DoubleIntegrator, FreeParticle, FreePlane, PlanarIntegrator

LENGTH, DURATION, OWN = 1.0, 2.0, 3.0
# Rest to rest over a distance d in a time T takes full thrust one way and
# then the other: the least is 4 d / T^2.
LEAST = 4.0 * LENGTH / DURATION**2


def line(mass: bool = False, thrust: float = OWN) -> tuple[Problem, Guess]:
    """Rest to rest along a line on a thruster that pushes either way."""
    model = ThrustWithMass(FreeParticle(), 2.0) if mass else DoubleIntegrator()
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, *([1.0] if mass else [])],
        xf=[LENGTH, 0.0, *([np.nan] if mass else [])],
        cost=Cost.L1_CONTROL,
        control_lower=[-thrust],
        control_upper=[thrust],
        tf_bounds=(DURATION, DURATION),
    )
    t = np.linspace(0.0, DURATION, 21)
    s = t / DURATION
    x = [LENGTH * s * s * (3.0 - 2.0 * s), LENGTH * 6.0 * s * (1.0 - s) / DURATION]
    if mass:
        x.append(np.linspace(1.0, 0.6, t.size))
    push = LEAST * np.where(s < 0.5, 1.0, -1.0)
    return problem, Guess(t, np.column_stack(x), push[:, None])


def test_least_thrust_on_a_line_is_the_closed_form() -> None:
    problem, guess = line()
    answer = least_thrust(problem, guess, 20)
    assert isinstance(answer, LeastThrust)
    assert answer.success
    assert answer.level == pytest.approx(LEAST, rel=1e-6)
    assert answer.own_level == OWN and answer.enough
    # Flat out the whole way: one way, then the other.
    assert np.abs(answer.solution.u[:, 0]).min() > 0.99 or answer.solution.t.size > 21
    summary = answer.summary()
    assert summary["check"] == "pass" and summary["converged"] and summary["enough"]
    to_mms2 = 1e6 * float(units.accel_to_kms2(1.0))
    assert summary["least_thrust_mms2"] == pytest.approx(LEAST * to_mms2, rel=1e-6)
    assert summary["least_thrust_n"] == pytest.approx(LEAST * to_mms2, rel=1e-6)  # 1,000 kg
    assert summary["own_thrust_n"] == pytest.approx(OWN * to_mms2)
    assert summary["full_throttle_days"] == pytest.approx(summary["flight_days"], rel=0.02)
    assert answer.rows() == answer.solution.rows()


def test_one_engine_in_a_plane_needs_the_same_along_the_line_it_flies() -> None:
    reach = math.hypot(LENGTH, 0.5)
    problem = Problem(
        model=PlanarIntegrator(),
        x0=[0.0, 0.0, 0.0, 0.0],
        xf=[LENGTH, 0.5, 0.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-OWN, -OWN],
        control_upper=[OWN, OWN],
        control_norm_max=OWN,
        tf_bounds=(DURATION, DURATION),
    )
    _, along = line()
    x = np.column_stack([along.x[:, 0], 0.5 * along.x[:, 0], along.x[:, 1], 0.5 * along.x[:, 1]])
    guess = Guess(along.t, x, np.column_stack([along.u[:, 0], 0.5 * along.u[:, 0]]))
    answer = least_thrust(problem, guess, 20)
    assert answer.success
    assert answer.level == pytest.approx(4.0 * reach / DURATION**2, rel=1e-6)


def test_the_level_divides_what_flies_from_what_does_not_with_and_without_mass() -> None:
    problem, guess = line()
    answer = least_thrust(problem, guess, 20)
    # Just above the least thrust the problem as posed solves, from the
    # least-thrust flight itself; just below, it does not.
    above, _ = line(thrust=1.02 * answer.level)
    assert solve(above, answer.as_guess(), 20).success
    below, _ = line(thrust=0.98 * answer.level)
    assert not solve(below, answer.as_guess(), 20).success
    weak = least_thrust(below, guess, 20)
    assert weak.level == pytest.approx(answer.level, rel=1e-5)
    assert not weak.enough and not weak.summary()["enough"]
    # With its mass the vehicle lightens as it burns, so the level found on a
    # constant mass is on the safe side: an engine a little below it flies.
    lighter, _ = line(mass=True, thrust=0.9 * answer.level)
    flown = solve(lighter, _with_mass(answer), 20)
    assert flown.success, flown.status
    with pytest.raises(ValueError, match="without the vehicle's mass"):
        least_thrust_problem(lighter)


def _with_mass(answer: LeastThrust) -> Guess:
    guess = answer.as_guess()
    mass = np.linspace(1.0, 0.6, guess.t.size)
    return Guess(guess.t, np.column_stack([guess.x, mass]), guess.u * mass[:, None])


def test_an_engine_posed_too_weak_still_finds_the_level_above_it() -> None:
    # The same line with an engine a fifth of what it takes: twice its own
    # level is not enough, so the top of the search doubles until the answer
    # is inside it. The answer is the closed form whatever engine was posed.
    strong, guess = line()
    weak, _ = line(thrust=LEAST / 5.0)
    known = least_thrust(strong, guess, 20)
    answer = least_thrust(weak, guess, 20)
    assert answer.success and not answer.capped and not answer.enough
    assert answer.level == pytest.approx(known.level, rel=1e-6)
    assert answer.own_level == pytest.approx(LEAST / 5.0)
    # With the search stopped short the level sits at its top and says so.
    short = least_thrust(weak, guess, 20, ceiling=2.0)
    assert short.capped and not short.success
    assert short.level == pytest.approx(2.0 * LEAST / 5.0, rel=1e-6)
    with pytest.raises(ValueError, match="highest <= ceiling"):
        least_thrust(weak, guess, 20, highest=4.0, ceiling=2.0)
    with pytest.raises(ValueError, match="lowest < highest"):
        least_thrust_problem(weak, lowest=1.0, highest=0.5)


def test_what_has_no_thrust_level_is_refused() -> None:
    problem, _ = line()
    with pytest.raises(ValueError, match="act in an instant"):
        least_thrust_problem(problem.replace(model=ImpulsiveControl(FreeParticle())))
    with pytest.raises(ValueError, match="one limit to scale"):
        least_thrust_problem(problem.replace(control_lower=[-1.0], control_upper=[2.0]))
    electric = Problem(
        model=PowerLimitedThrust(FreePlane(), 1.0),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        tf_bounds=(1.0, 2.0),
    )
    with pytest.raises(ValueError, match="sized by its power"):
        least_thrust_problem(electric)
    posed = least_thrust_problem(problem)
    with pytest.raises(ValueError, match="extra states"):
        least_thrust_problem(posed)
    assert posed.model.state_names[-1] == "Thrust level"
    assert posed.cost is Cost.END and posed.control_upper.tolist() == [1.0]


@pytest.mark.slow
def test_leaving_the_halo_past_the_keepout_sphere_takes_half_a_newton_a_tonne() -> None:
    # One engine, a free start, 50 days. The halo dips inside the sphere every
    # revolution, so the vehicle must push clear in its first days outside:
    # the engine runs flat out for five days and the level is 0.526 mm/s^2,
    # 0.526 N on 1,000 kg. A 0.245 N engine on that vehicle cannot leave.
    reference = escape_problem()
    first = solve(reference, burn_coast_guess(reference))
    free = solve(escape_problem(max_days=50.0, free_departure=True), first.as_guess())
    problem = escape_problem(max_days=50.0, free_departure=True, single_thruster=True)
    seed = solve(problem, free.as_guess())
    assert seed.success, seed.status
    answer = least_thrust(problem, seed.as_guess())
    assert answer.success
    summary = answer.summary(mass_kg=1000.0)
    assert summary["least_thrust_n"] == pytest.approx(0.5265, rel=0.01)
    assert summary["own_thrust_n"] == pytest.approx(1.0, rel=1e-6) and summary["enough"]
    assert 3.0 < summary["full_throttle_days"] < 8.0
    assert answer.summary(mass_kg=400.0)["least_thrust_n"] < 0.245
    weak = escape_problem(
        max_days=50.0, free_departure=True, single_thruster=True, a_max_ms2=0.245e-3
    )
    assert least_thrust_problem(weak).x0[-1] < answer.level
    # Posed with that engine, the search widens past twice its level and
    # arrives at the same half newton.
    from_weak = least_thrust(weak, seed.as_guess())
    assert from_weak.success and not from_weak.enough
    assert from_weak.level == pytest.approx(answer.level, rel=0.01)
