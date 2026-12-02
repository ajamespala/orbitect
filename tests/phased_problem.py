"""A burn, a coast and a burn on a line, as one problem and as three phases.

A vehicle with nothing else acting on it goes one unit of distance from rest to
rest in two units of time, on an engine that can push either way. The least
propellant is a burn, a coast and a burn. Posed as three phases, the two burns
may use different engines; with the same engine in both, the three phases are
the one-phase problem again.
"""

import numpy as np

from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Phases, Problem

from toy_models import FreeParticle

THRUST, DISTANCE, DURATION = 2.0, 1.0, 2.0
EXHAUST = 3.0


def one_phase(exhaust: float = EXHAUST) -> tuple[Problem, Guess]:
    """The whole flight as a single problem."""
    problem = Problem(
        model=ThrustWithMass(FreeParticle(), exhaust),
        x0=[0.0, 0.0, 1.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-THRUST],
        control_upper=[THRUST],
        tf_bounds=(DURATION, DURATION),
        xf=[DISTANCE, 0.0, np.nan],
    )
    t = np.linspace(0.0, DURATION, 21)
    x = np.column_stack([DISTANCE * t / DURATION, np.full(t.size, 0.5), np.ones(t.size)])
    u = np.where(t < 0.3, 1.0, np.where(t > 1.7, -1.0, 0.0))[:, None]
    return problem, Guess(t, x, u)


def three_phases(
    first: float = EXHAUST, second: float = EXHAUST, propellant: float | None = None
) -> tuple[Phases, tuple[Guess, ...]]:
    """A burn on one engine, a coast, and a burn on another, sharing one tank.

    ``propellant`` is the most the two burns may spend together, as a share of
    the initial mass.
    """
    spans = ((0.0, 0.3), (0.3, 1.7), (1.7, 2.0))
    limits = ((0.0, THRUST), (0.0, 0.0), (-THRUST, 0.0))
    problems, guesses = [], []
    for k, ((begin, end), (low, high), exhaust) in enumerate(
        zip(spans, limits, (first, first, second), strict=True)
    ):
        last = k == 2
        end_state = [DISTANCE, 0.0, np.nan]
        problems.append(
            Problem(
                model=ThrustWithMass(FreeParticle(), exhaust),
                x0=[0.0, 0.0, 1.0] if k == 0 else [DISTANCE * begin / DURATION, 0.5, 1.0],
                cost=Cost.L1_CONTROL,
                control_lower=[low],
                control_upper=[high],
                # Each phase's own duration, kept away from zero.
                tf_bounds=(0.02, DURATION),
                xf=end_state if last else None,
                time_tiebreak=0.0,
            )
        )
        t = np.linspace(begin, end, 9)
        x = np.column_stack([DISTANCE * t / DURATION, np.full(t.size, 0.5), np.ones(t.size)])
        u = np.full((t.size, 1), 0.5 * (low + high))
        guesses.append(Guess(t, x, u))
    if propellant is not None:
        tank = Constraint("Propellant on board", lambda x: x[2], lower=1.0 - propellant)
        problems[-1] = problems[-1].replace(terminal=(tank,))
    phases = Phases(
        tuple(problems), names=("Burn", "Coast", "Brake"), total_time=(DURATION, DURATION)
    )
    return phases, tuple(guesses)
