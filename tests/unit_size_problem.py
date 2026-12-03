"""One transfer about the Earth posed in two unit systems, shared by the scaling tests.

A quarter turn from a circular orbit of 7,000 km radius to a circular orbit a
fifth wider, minimizing thrust energy. In canonical units (the radius and the
orbit's own time unit) every number is near one. In kilometres and seconds the
positions are thousands, the velocities a few and the thrust a millionth.
"""

import math

import numpy as np

from orbitect.models.thrust import AccelerationControl
from orbitect.models.two_body import TwoBody
from orbitect.optimize import Cost, Guess, Problem

RADIUS_KM, MU_KM3S2 = 7000.0, 398600.4418
TIME_S = math.sqrt(RADIUS_KM**3 / MU_KM3S2)
WIDER, TURN = 1.2, 0.5 * math.pi


def transfer(length: float, time: float) -> tuple[Problem, Guess]:
    """The transfer with ``length`` km as the unit of length and ``time`` s of time."""
    radius, mu = RADIUS_KM / length, MU_KM3S2 * time**2 / length**3
    speed = math.sqrt(mu / radius)
    duration = TURN * math.sqrt(radius**3 / mu) * 1.15
    start = np.array([radius, 0.0, 0.0, 0.0, speed, 0.0])
    end = np.array(
        [
            WIDER * radius * math.cos(TURN),
            WIDER * radius * math.sin(TURN),
            0.0,
            -speed / math.sqrt(WIDER) * math.sin(TURN),
            speed / math.sqrt(WIDER) * math.cos(TURN),
            0.0,
        ]
    )
    limit = 0.5 * mu / radius**2
    problem = Problem(
        model=AccelerationControl(TwoBody(mu)),
        x0=start,
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-limit] * 3,
        control_upper=[limit] * 3,
        tf_bounds=(duration, duration),
        xf=end,
    )
    # A guess that turns with the orbit and widens steadily.
    t = np.linspace(0.0, duration, 31)
    angle, r = TURN * t / duration, radius * (1.0 + (WIDER - 1.0) * t / duration)
    v = np.sqrt(mu / r)
    x = np.column_stack(
        [r * np.cos(angle), r * np.sin(angle), 0 * t, -v * np.sin(angle), v * np.cos(angle), 0 * t]
    )
    return problem, Guess(t, x, np.zeros((t.size, 3)))
