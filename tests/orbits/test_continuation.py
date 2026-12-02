"""Continuation along a curve of solutions, on curves with known shapes."""

import math
import time

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.orbits.continuation import ContinuationError, Curve, tangent, trace_curve
from orbitect.propagate import propagate


class Equation:
    """One equation in two unknowns, with its gradient written out."""

    names = ("x", "period")

    def value(self, x: float, y: float) -> float:
        raise NotImplementedError

    def gradient(self, x: float, y: float) -> tuple[float, float]:
        raise NotImplementedError

    def evaluate(self, unknowns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = (float(v) for v in unknowns)
        return np.array([self.value(x, y)]), np.array([self.gradient(x, y)])

    def orbit(self, unknowns: np.ndarray) -> tuple[np.ndarray, float]:
        return unknowns[:1], float(unknowns[1])

    def unknowns(self, x0: np.ndarray, period: float) -> np.ndarray:
        return np.array([x0[0], period])


class Circle(Equation):
    """x^2 + y^2 = 1: a closed curve that folds in both unknowns."""

    def value(self, x: float, y: float) -> float:
        return x * x + y * y - 1.0

    def gradient(self, x: float, y: float) -> tuple[float, float]:
        return 2.0 * x, 2.0 * y


class Parabola(Equation):
    """x = y^2: a curve that turns back in x at the origin."""

    def value(self, x: float, y: float) -> float:
        return x - y * y

    def gradient(self, x: float, y: float) -> tuple[float, float]:
        return 1.0, -2.0 * y


class Cross(Equation):
    """y (y - x) = 0: two straight branches, y = 0 and y = x, crossing at the origin."""

    def value(self, x: float, y: float) -> float:
        return y * (y - x)

    def gradient(self, x: float, y: float) -> tuple[float, float]:
        return -y, 2.0 * y - x


def test_tangent_is_the_direction_the_jacobian_sends_to_zero() -> None:
    np.testing.assert_allclose(np.abs(tangent([[0.0, 3.0, 0.0], [1.0, 0.0, 0.0]])), [0, 0, 1])
    direction = tangent([[2.0, 2.0]])
    assert abs(direction @ np.array([1.0, -1.0])) == pytest.approx(math.sqrt(2.0))
    assert np.linalg.norm(direction) == pytest.approx(1.0)


def test_pseudo_arclength_goes_all_the_way_round_a_circle() -> None:
    # Four folds: two in x and two in y. Distance along the curve does not notice.
    curve = trace_curve(Circle(), [0.0, 1.0], toward=("x", 1), step=0.05, max_step=0.05)
    assert isinstance(curve, Curve)
    assert curve.closed
    assert "returned to its start" in curve.reason
    radius = np.hypot(curve.points[:, 0], curve.points[:, 1])
    np.testing.assert_allclose(radius, 1.0, rtol=0.0, atol=1e-11)
    # Tangents are unit vectors at right angles to the radius.
    np.testing.assert_allclose(np.linalg.norm(curve.tangents, axis=1), 1.0, rtol=1e-12)
    assert np.abs(np.sum(curve.tangents * curve.points, axis=1)).max() < 1e-9
    # It set off toward rising x, so it runs clockwise from the top. It stops at
    # the first solution within one step of the start, so the distance covered is
    # a full turn less at most one step.
    assert curve.points[1, 0] > 0.0
    assert 2.0 * math.pi - 0.051 < curve.arclength[-1] < 2.0 * math.pi
    assert np.linalg.norm(curve.points[-1] - curve.points[0]) < 0.05
    # A step goes 0.05 along the tangent and is then corrected sideways, so the
    # chord between two solutions is a little longer.
    assert 0.05 <= np.diff(curve.arclength).min() <= np.diff(curve.arclength).max() < 0.0501
    assert len(curve) == curve.points.shape[0] == curve.iterations.size


def test_natural_parameter_stops_at_a_fold_and_says_so() -> None:
    curve = trace_curve(
        Circle(), [0.0, 1.0], toward=("x", 1), method="natural", step=0.05, max_step=0.05
    )
    assert not curve.closed
    assert "a fold" in curve.reason
    assert "'x'" in curve.reason
    # It gets within the smallest step of the fold at x = 1 and no further.
    assert 1.0 - 1e-6 < curve.points[-1, 0] <= 1.0
    assert np.all(np.diff(curve.points[:, 0]) > 0.0)
    # The stepped unknown moves by the step, not the distance along the curve.
    assert np.diff(curve.points[:5, 0]) == pytest.approx(0.05)


def test_pseudo_arclength_passes_the_fold_the_natural_parameter_cannot() -> None:
    def past(unknowns: np.ndarray) -> bool:
        return bool(unknowns[1] < -1.0)

    options = {"toward": ("period", -1), "step": 0.05, "max_step": 0.1, "stop": past}
    around = trace_curve(Parabola(), [1.0, 1.0], **options)
    assert around.reason == "the stopping condition was met"
    np.testing.assert_allclose(around.points[:, 0], around.points[:, 1] ** 2, atol=1e-11)
    assert around.points[-1, 1] < -1.0
    # x fell to the fold at zero and rose again.
    assert around.points[:, 0].min() < 0.01
    assert around.points[-1, 0] > 1.0

    stuck = trace_curve(
        Parabola(), [1.0, 1.0], toward=("x", -1), method="natural", step=0.05, max_step=0.1
    )
    assert "a fold" in stuck.reason
    assert 0.0 <= stuck.points[-1, 0] < 1e-6
    assert stuck.points[-1, 1] > 0.0


def test_walk_stays_on_its_branch_through_a_crossing() -> None:
    # At the origin the two lines cross and the Jacobian vanishes. The walk along
    # y = 0 must come out the other side still on y = 0, not turn onto y = x.
    curve = trace_curve(
        Cross(),
        [-1.0, 0.0],
        toward=("x", 1),
        step=0.07,
        max_step=0.07,
        stop=lambda unknowns: bool(unknowns[0] > 1.0),
    )
    assert curve.reason == "the stopping condition was met"
    assert np.abs(curve.points[:, 1]).max() < 1e-9
    assert curve.points[-1, 0] > 1.0
    assert np.all(np.diff(curve.points[:, 0]) > 0.0)


def test_step_grows_when_corrections_are_easy_and_respects_its_cap() -> None:
    curve = trace_curve(
        Cross(), [-1.0, -1.0], toward=("x", 1), step=0.01, max_step=0.2, max_points=12
    )
    steps = np.diff(curve.arclength)
    assert steps[0] == pytest.approx(0.01)
    assert steps.max() == pytest.approx(0.2)
    assert np.all(np.diff(steps) >= -1e-12)
    assert curve.reason == "reached the limit of 12 solutions"
    assert len(curve) == 12


def test_direction_follows_toward() -> None:
    up = trace_curve(Parabola(), [1.0, 1.0], toward=("period", 1), max_points=3)
    down = trace_curve(Parabola(), [1.0, 1.0], toward=("period", -1), max_points=3)
    assert up.points[1, 1] > 1.0 > down.points[1, 1]
    # The start is corrected first: (1.2, 1) is off the parabola.
    fixed = trace_curve(Parabola(), [1.2, 1.0], toward=("period", 1), max_points=2)
    assert fixed.points[0, 0] == pytest.approx(fixed.points[0, 1] ** 2, abs=1e-11)


def test_bad_requests_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot head toward 'vy'"):
        trace_curve(Circle(), [0.0, 1.0], toward=("vy", 1))
    with pytest.raises(ValueError, match=r"\+1 or -1"):
        trace_curve(Circle(), [0.0, 1.0], toward=("x", 2))
    with pytest.raises(ValueError, match="unknown method"):
        trace_curve(Circle(), [0.0, 1.0], method="secant")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot step 'z'"):
        trace_curve(Circle(), [0.0, 1.0], method="natural", parameter="z")
    with pytest.raises(ValueError, match="min_step <= step <= max_step"):
        trace_curve(Circle(), [0.0, 1.0], step=1.0, max_step=0.1)
    # At (1, 0) the circle runs straight up: x does not change there.
    with pytest.raises(ContinuationError, match="does not change along the curve"):
        trace_curve(Circle(), [1.0, 0.0], toward=("x", 1))
    # From the center of the circle the linearized equation has no solution.
    with pytest.raises(ContinuationError, match="could not be corrected"):
        trace_curve(Circle(), [0.0, 0.0], toward=("x", 1))


# --- Progress and time limits ------------------------------------------------------


def test_walk_reports_each_solution_and_hands_it_over() -> None:
    seen: list[ProgressUpdate] = []
    handed: list[np.ndarray] = []
    curve = trace_curve(
        Circle(),
        [0.0, 1.0],
        toward=("x", 1),
        step=0.05,
        max_step=0.05,
        max_points=6,
        progress=seen.append,
        on_point=handed.append,
    )
    assert curve.complete
    assert [update.done for update in seen] == [1, 2, 3, 4, 5, 6]
    # A walk has no total: it ends when the curve does.
    assert all(update.total is None and update.fraction is None for update in seen)
    np.testing.assert_array_equal(np.array(handed), curve.points)


def test_walk_stops_at_its_time_limit_and_says_so() -> None:
    def slow(update: ProgressUpdate) -> None:
        time.sleep(0.02)

    curve = trace_curve(
        Circle(),
        [0.0, 1.0],
        toward=("x", 1),
        step=0.05,
        max_step=0.05,
        max_seconds=0.07,
        progress=slow,
    )
    assert not curve.complete
    assert not curve.closed
    assert curve.reason == "the time limit of 0.07 s was reached"
    # The corrected start is always there, and what was reached is on the curve.
    assert 1 <= len(curve) < 20
    np.testing.assert_allclose(np.hypot(curve.points[:, 0], curve.points[:, 1]), 1.0, atol=1e-11)


class Sluggish:
    """A two-state model whose right-hand side takes a millisecond to evaluate."""

    state_dim = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        time.sleep(1e-3)
        return np.array([x[1], -x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])


class FlownCircle(Circle):
    """The circle, but every evaluation right of ``slow_beyond`` flies a slow trajectory."""

    def __init__(self, slow_beyond: float) -> None:
        self.slow_beyond = slow_beyond

    def evaluate(self, unknowns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if unknowns[0] > self.slow_beyond:
            # Thousands of evaluations: tens of seconds if nothing stops it.
            propagate(Sluggish(), [1.0, 0.0], (0.0, 5000.0))
        return super().evaluate(unknowns)


def test_the_time_limit_reaches_inside_a_single_slow_correction() -> None:
    began = time.monotonic()
    curve = trace_curve(
        FlownCircle(0.3), [0.0, 1.0], toward=("x", 1), step=0.05, max_step=0.05, max_seconds=0.5
    )
    # The walk is quick up to x = 0.3, then one correction alone would outlast the limit.
    assert time.monotonic() - began < 1.0
    assert not curve.complete
    assert curve.reason == "the time limit of 0.5 s was reached"
    assert 0.2 < curve.points[-1, 0] <= 0.3


def test_the_starting_correction_obeys_the_time_limit_too() -> None:
    began = time.monotonic()
    with pytest.raises(ContinuationError, match="time limit"):
        trace_curve(FlownCircle(-2.0), [0.0, 1.0], toward=("x", 1), max_seconds=0.3)
    assert time.monotonic() - began < 0.8


def test_a_trial_that_takes_far_too_long_is_dropped_and_the_step_shortened() -> None:
    told: list[str] = []
    began = time.monotonic()
    curve = trace_curve(
        FlownCircle(0.3),
        [0.0, 1.0],
        toward=("x", 1),
        step=0.05,
        max_step=0.05,
        min_step=0.02,
        progress=lambda update: told.append(update.message),
    )
    # No time limit at all: the walk still ends, because each slow trial is
    # given up after a second and the step halves down to its floor.
    assert time.monotonic() - began < 6.0
    assert curve.complete
    assert curve.reason == "no solution found even with a step of 0.02"
    assert 0.2 < curve.points[-1, 0] <= 0.3
    assert any(message.startswith("shortening the step") for message in told)
    with pytest.raises(ValueError, match="patience"):
        trace_curve(Circle(), [0.0, 1.0], toward=("x", 1), patience=0.0)
