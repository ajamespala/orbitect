"""A small sizing problem shared by tests: an engine at fixed power, exhaust velocity free.

A vehicle on a line, with nothing else acting on it, goes one unit of distance
from rest to rest in two units of time. Its engine has a fixed jet power, so
its thrust is twice the power over the exhaust velocity: a low exhaust velocity
gives short, wasteful burns and a high one barely enough thrust. The least
propellant lies in between.
"""

import numpy as np

from orbitect.models.extended import Extended, Total
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Cost, EndCost, Guess, Problem, state_limit

from toy_models import FreeParticle

POWER = 5.0  # jet power per unit of initial mass
DISTANCE, DURATION = 1.0, 2.0


def sizing_model(nominal: float = 3.0) -> Extended:
    """The vehicle: its exhaust velocity a constant, its engine-on time a total."""
    return Extended(
        build=lambda c: ThrustWithMass(FreeParticle(), c["Exhaust velocity"]),
        constants={"Exhaust velocity": nominal},
        control_factor=lambda c: 2.0 * POWER / c["Exhaust velocity"],
        # Thrust paid for over the thrust level: the throttle, which adds up to
        # the time the engine runs.
        totals=(
            Total(
                "Engine-on time",
                lambda t, x, u, paid, c: paid * c["Exhaust velocity"] / (2.0 * POWER),
            ),
        ),
    )


def sizing_problem(
    lowest: float, highest: float, nominal: float | None = None, on_time: float | None = None
) -> Problem:
    """Least propellant with the exhaust velocity free between two values.

    ``on_time`` limits the time the engine may run, at any throttle.
    """
    model = sizing_model(0.5 * (lowest + highest) if nominal is None else nominal)
    n = model.state_dim
    low, high = np.full(n, np.nan), np.full(n, np.nan)
    chosen = model.index("Exhaust velocity")
    low[chosen], high[chosen] = lowest, highest
    xf = np.full(n, np.nan)
    xf[:2] = DISTANCE, 0.0
    return Problem(
        model=model,
        x0=model.start([0.0, 0.0, 1.0]),
        cost=Cost.END,
        end_cost=EndCost("Propellant", lambda x: -x[2], "of the initial mass"),
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(DURATION, DURATION),
        xf=xf,
        start_lower=low,
        start_upper=high,
        terminal=() if on_time is None else (state_limit(model, "Engine-on time", upper=on_time),),
    )


def sizing_guess(problem: Problem, points: int = 21) -> Guess:
    """Full throttle forward for the first half and back for the second."""
    t = np.linspace(0.0, DURATION, points)
    x = np.tile(problem.x0, (points, 1))
    x[:, 0] = np.linspace(0.0, DISTANCE, points)
    x[:, 1] = DISTANCE / DURATION
    u = np.where(t < 0.5 * DURATION, 0.5, -0.5)[:, None]
    return Guess(t, x, u)
