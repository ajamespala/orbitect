r"""Textbook optimal control problems, posed through the engine's own interface.

Each builder returns a :class:`orbitect.optimize.Problem` and a starting
:class:`orbitect.optimize.Guess`. Nothing about them is special to the
benchmark suite: they are ordinary problems that any transcription solves and
both reports check. Where an answer has a closed form, a function here gives it.

Bryson-Denham
    A cart on a line, :math:`\ddot x = u`, from :math:`x = 0, \dot x = 1` to
    :math:`x = 0, \dot x = -1` in unit time with :math:`x \le l`, minimizing
    :math:`\tfrac12\int u^2\,dt`. A state constraint with a boundary arc.

Brachistochrone
    A bead sliding without friction from rest to a given point in least time.
    The control is the direction of travel as a unit vector, so the dynamics
    are linear in it.

Goddard rocket
    A rocket going straight up through drag and inverse-square gravity, with
    thrust between zero and a limit, maximizing its final altitude. Its optimal
    thrust has a singular arc, where it is neither off nor full.

Hypersensitive
    :math:`\dot x = -x^3 + u` over a long, fixed time, minimizing
    :math:`\tfrac12\int (x^2 + u^2)\,dt`. The answer is two thin boundary
    layers joined by a long rest at zero, which a uniform mesh cannot resolve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from orbitect.benchmarks.equations import EquationModel, exp
from orbitect.optimize.collocation import Guess
from orbitect.optimize.problem import Constraint, Cost, EndCost, Problem

__all__ = [
    "NONDIMENSIONAL",
    "Posed",
    "brachistochrone",
    "brachistochrone_time",
    "bryson_denham",
    "bryson_denham_cost",
    "goddard",
    "hypersensitive",
    "hypersensitive_limit",
]


@dataclass(frozen=True)
class _Unscaled:
    """Units for problems that have none: one length unit is a metre, one time unit a second.

    The reports print lengths in km and speeds in m/s, so a textbook problem's
    numbers read directly as m/s, with lengths a thousandth of their value.
    """

    LU_km: float = 1e-3
    TU_s: float = 1.0

    @property
    def VU_kms(self) -> float:
        """Velocity unit, in km/s."""
        return self.LU_km / self.TU_s

    @property
    def AU_kms2(self) -> float:
        """Acceleration unit, in km/s^2."""
        return self.LU_km / self.TU_s**2


NONDIMENSIONAL = _Unscaled()
"""Scales for problems with no physical units."""


@dataclass(frozen=True)
class Posed:
    """A problem ready to solve: the problem, a starting guess and a first mesh.

    Attributes
    ----------
    problem : Problem
        The problem.
    guess : Guess
        A starting point.
    mesh : int or numpy.ndarray
        First mesh: a number of even intervals, or fractions from 0 to 1.
    """

    problem: Problem
    guess: Guess
    mesh: Any = 40


# --- Bryson-Denham ------------------------------------------------------------------


def bryson_denham_cost(limit: float = 1.0 / 9.0) -> float:
    r"""Least :math:`\tfrac12\int_0^1 u^2\,dt` for the Bryson-Denham problem, in closed form.

    Above :math:`l = 1/4` the limit is never reached and the cost is 2. Between
    1/6 and 1/4 the path touches the limit at mid-flight; below 1/6 it rides it
    for a while and the cost is :math:`4 / (9 l)`.

    Parameters
    ----------
    limit : float
        The largest allowed position :math:`l`, positive.
    """
    if not limit > 0.0:
        raise ValueError(f"limit must be positive, got {limit!r}")
    if limit >= 0.25:
        return 2.0
    if limit <= 1.0 / 6.0:
        return 4.0 / (9.0 * limit)
    # Touching at t = 1/2: on each half the cheapest cubic from (0, 1) to (l, 0).
    a, b = 4.0 * (1.0 - 4.0 * limit), -4.0 * (1.0 - 3.0 * limit)
    return 1.5 * a * a + 3.0 * a * b + 2.0 * b * b


def bryson_denham(limit: float = 1.0 / 9.0, *, max_control: float = 20.0) -> Posed:
    """Pose the Bryson-Denham problem: a cart that must turn back before a wall.

    Parameters
    ----------
    limit : float
        The wall: the largest allowed position. 1/9 is the textbook case.
    max_control : float
        Bound on the control's size, loose enough never to bind.
    """
    model = EquationModel(2, 1, lambda t, x, u: (x[1], u[0]), name="Cart on a line")
    wall = Constraint("Position limit", lambda x: limit - x[0], margin_unit="")
    problem = Problem(
        model=model,
        x0=np.array([0.0, 1.0]),
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.array([-max_control]),
        control_upper=np.array([max_control]),
        tf_bounds=(1.0, 1.0),
        xf=np.array([0.0, -1.0]),
        path=(wall,),
        scales=NONDIMENSIONAL,
    )
    t = np.linspace(0.0, 1.0, 21)
    guess = Guess(t, np.c_[limit * 4.0 * t * (1.0 - t), 1.0 - 2.0 * t], np.full((t.size, 1), -2.0))
    return Posed(problem, guess, 20)


# --- Brachistochrone ----------------------------------------------------------------


def _cycloid(x_end: float, y_end: float) -> tuple[float, float]:
    """Angle turned and radius of the cycloid from the origin through (x_end, y_end)."""
    if not (x_end > 0.0 and y_end > 0.0):
        raise ValueError("the end point must be ahead of and below the start")
    ratio = x_end / y_end
    angle = brentq(
        lambda p: (p - math.sin(p)) / (1.0 - math.cos(p)) - ratio, 1e-3, 2.0 * math.pi - 1e-3
    )
    return angle, y_end / (1.0 - math.cos(angle))


def brachistochrone_time(x_end: float = 1.0, y_end: float = 0.6, gravity: float = 1.0) -> float:
    """Least time to slide from rest to ``(x_end, y_end)``, ``y`` downward: the cycloid's."""
    angle, radius = _cycloid(x_end, y_end)
    return angle * math.sqrt(radius / gravity)


def brachistochrone(x_end: float = 1.0, y_end: float = 0.6, gravity: float = 1.0) -> Posed:
    """Pose the brachistochrone: least time from rest at the origin to a point below.

    The state is ``(x, y, v)`` with ``y`` downward and the control the direction
    of travel ``(u1, u2)`` with ``|u| <= 1``, so that ``x' = v u1``,
    ``y' = v u2`` and ``v' = g u2``: linear in the control, as the Pontryagin
    report needs. The optimum uses the whole unit length.
    """
    model = EquationModel(
        3,
        2,
        lambda t, x, u: (x[2] * u[0], x[2] * u[1], gravity * u[1]),
        position_dim=2,
        name="Bead on a wire",
    )
    problem = Problem(
        model=model,
        x0=np.zeros(3),
        cost=Cost.TIME,
        control_lower=-np.ones(2),
        control_upper=np.ones(2),
        control_norm_max=1.0,
        tf_bounds=(1e-3, 10.0 * brachistochrone_time(x_end, y_end, gravity)),
        xf=np.array([x_end, y_end, np.nan]),
        scales=NONDIMENSIONAL,
    )
    # A straight slide, a little slow.
    tf = 1.2 * math.sqrt(2.0 * (x_end**2 + y_end**2) / (gravity * y_end))
    t = np.linspace(0.0, tf, 31)
    s = t / tf
    slope = np.array([x_end, y_end]) / math.hypot(x_end, y_end)
    states = np.c_[x_end * s, y_end * s, np.sqrt(2.0 * gravity * y_end * s)]
    guess = Guess(t, states, np.tile(slope, (t.size, 1)))
    return Posed(problem, guess, 100)


# --- Goddard rocket -----------------------------------------------------------------


def goddard(
    *,
    thrust_ratio: float = 3.5,
    drag_scale: float = 620.0,
    density_scale: float = 500.0,
    final_mass: float = 0.6,
) -> Posed:
    r"""Pose the Goddard rocket in the scaled form of the COPS benchmark set.

    Units are the launch radius, the launch mass and the surface gravity
    :math:`g_0`. The state is altitude :math:`h` (from the planet's centre),
    speed :math:`v` and mass :math:`m`; the control is the thrust :math:`T`:

    .. math::

        \dot h = v, \quad
        \dot v = \frac{T - D}{m} - \frac{1}{h^2}, \quad
        \dot m = -\frac{T}{c}, \quad
        D = D_c v^2 e^{-h_c (h - 1)}

    with :math:`c = 1/2`, :math:`D_c = v_c / 2`, :math:`0 \le T \le T_c` and
    the final mass fixed. The final altitude is maximized, with the flight time
    free.

    Parameters
    ----------
    thrust_ratio : float
        Largest thrust over the launch weight, :math:`T_c`.
    drag_scale : float
        :math:`v_c`; the drag coefficient is half of it.
    density_scale : float
        :math:`h_c`, how fast the air thins with altitude.
    final_mass : float
        Mass at burnout, as a fraction of the launch mass.
    """
    exhaust = 0.5
    drag_coefficient = 0.5 * drag_scale

    def equations(t: Any, x: Any, u: Any) -> tuple[Any, ...]:
        h, v, m = x
        drag = drag_coefficient * v * v * exp(-density_scale * (h - 1.0))
        return v, (u[0] - drag) / m - 1.0 / (h * h), -u[0] / exhaust

    model = EquationModel(3, 1, equations, position_dim=1, name="Rocket going straight up")
    altitude = EndCost("Final altitude, negated", lambda x: -x[0])
    problem = Problem(
        model=model,
        x0=np.array([1.0, 0.0, 1.0]),
        cost=Cost.END,
        end_cost=altitude,
        control_lower=np.zeros(1),
        control_upper=np.array([thrust_ratio]),
        tf_bounds=(0.01, 1.0),
        xf=np.array([np.nan, np.nan, final_mass]),
        scales=NONDIMENSIONAL,
    )
    # Burn out evenly over a fifth of a time unit, climbing a little.
    tf = 0.2
    t = np.linspace(0.0, tf, 41)
    s = t / tf
    states = np.c_[1.0 + 0.01 * s, 0.1 * np.sin(np.pi * s), 1.0 - (1.0 - final_mass) * s]
    thrust = np.full((t.size, 1), (1.0 - final_mass) * exhaust / tf)
    return Posed(problem, Guess(t, states, thrust), 40)


# --- Hypersensitive -----------------------------------------------------------------


def _layer(a: float, sign: float) -> float:
    w = a * a
    return sign * w * w / 4.0 + 0.25 * (w * math.sqrt(w * w + 1.0) + math.asinh(w))


def hypersensitive_limit(start: float = 1.0, end: float = 1.5) -> float:
    r"""Return the hypersensitive cost as the flight time grows without bound.

    The answer leaves ``start`` along the stable direction, rests at zero and
    climbs to ``end`` along the unstable one. Each layer's cost follows from the
    Hamilton-Jacobi-Bellman equation: with :math:`V' = \mp x^3 + x\sqrt{x^4+1}`,

    .. math::

        J_\infty = \int_0^{x_0} \left(-s^3 + s\sqrt{s^4+1}\right) ds
                 + \int_0^{x_f} \left(s^3 + s\sqrt{s^4+1}\right) ds.

    At a flight time of 10,000 the difference from this limit is far below
    rounding.
    """
    return _layer(start, -1.0) + _layer(end, 1.0)


def hypersensitive(final_time: float = 10_000.0, start: float = 1.0, end: float = 1.5) -> Posed:
    r"""Pose the hypersensitive problem.

    The running cost :math:`\tfrac12(x^2 + u^2)` depends on the state, which a
    :class:`Problem` does not take directly, so it is carried as a second state
    :math:`q` with :math:`\dot q = \tfrac12(x^2 + u^2)`, and :math:`q(t_f)` is
    minimized. The dynamics then hold a square of the control, which the
    Pontryagin report covers as it does the energy cost.

    The first mesh is graded towards both ends, where the boundary layers are,
    and the guess is the two layers of the linearized problem.
    """
    if not final_time > 2.0:
        raise ValueError(f"final_time must exceed 2, got {final_time!r}")
    model = EquationModel(
        2,
        1,
        lambda t, x, u: (-(x[0] ** 3) + u[0], 0.5 * (x[0] * x[0] + u[0] * u[0])),
        position_dim=1,
        name="Hypersensitive",
    )
    total = EndCost("Accumulated cost", lambda x: x[1])
    problem = Problem(
        model=model,
        x0=np.array([start, 0.0]),
        cost=Cost.END,
        end_cost=total,
        control_lower=np.array([-50.0]),
        control_upper=np.array([50.0]),
        tf_bounds=(final_time, final_time),
        xf=np.array([end, np.nan]),
        scales=NONDIMENSIONAL,
    )
    edge = np.geomspace(1e-2, final_time / 2.0, 40)
    t = np.unique(np.r_[0.0, edge, final_time - edge[::-1], final_time])
    x = start * np.exp(-t) + end * np.exp(t - final_time)
    u = -start * np.exp(-t) + end * np.exp(t - final_time) + x**3
    rate = 0.5 * (x * x + u * u)
    q = np.r_[0.0, np.cumsum(0.5 * np.diff(t) * (rate[1:] + rate[:-1]))]
    fractions = np.geomspace(1e-4, 0.5, 30)
    mesh: NDArray[np.float64] = np.unique(np.r_[0.0, fractions, 1.0 - fractions, 1.0])
    return Posed(problem, Guess(t, np.c_[x, q], u[:, None]), mesh)
