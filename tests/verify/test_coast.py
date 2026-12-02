"""The long coast after a flight ends, and whether the vehicle comes back."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.two_body import TwoBody
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.coast import CoastReport, coast_from, coast_on

MU = EARTH_MOON.mu
CR = CR3BP(MU)
DAY = float(units.days_to_nd(1.0))
YEAR = 365.25 * DAY
L2_RADIUS = float(np.linalg.norm(CR.lagrange_points()[1]))
C_L2 = float(CR.jacobi_constant([*CR.lagrange_points()[1], 0.0, 0.0, 0.0]))

# A circular orbit of radius 2 about the barycenter, seen from the rotating
# frame. Its Jacobi constant is above L2's, so in the CR3BP it can never come in.
OUTSIDE = np.array([2.0, 0.0, 0.0, 0.0, 1.0 / math.sqrt(2.0) - 2.0, 0.0])
# At rest in the inertial frame, 1.5 LU out: it falls straight in.
FALLING = np.array([1.5, 0.0, 0.0, 0.0, -1.5, 0.0])


def test_a_sealed_coast_never_returns_in_the_cr3bp() -> None:
    assert CR.jacobi_constant(OUTSIDE) > C_L2
    report = coast_from(CR, 0.0, OUTSIDE, 10 * YEAR)
    assert isinstance(report, CoastReport)
    assert report.passed and report.complete and not report.returned
    assert report.return_radius == pytest.approx(L2_RADIUS, rel=1e-12)
    assert report.duration_days == pytest.approx(3652.5, rel=1e-12)
    # The orbit is nearly circular: it stays near 2 LU the whole time.
    assert 1.8 < report.closest < 2.0
    assert report.jacobi is not None
    assert np.ptp(report.jacobi) < 1e-8
    assert str(report).startswith("PASS: Stays away for 10.0 years")
    summary = report.summary()
    assert summary["passed"] and summary["return_days"] is None
    assert summary["return_radius_km"] == pytest.approx(L2_RADIUS * EARTH_MOON.LU_km)
    assert summary["closest_km"] == pytest.approx(report.closest * EARTH_MOON.LU_km)
    assert 0.0 <= summary["closest_days"] <= 3652.5
    assert summary["farthest_km"] > summary["closest_km"]
    assert summary["jacobi_min"] <= summary["jacobi_start"] <= summary["jacobi_max"]
    row = report.rows()[-1]
    assert set(row) == {"t_days", "position_km", "distance_km", "jacobi"}
    assert row["t_days"] == pytest.approx(3652.5)
    assert row["distance_km"] == pytest.approx(np.linalg.norm(row["position_km"]))


def test_a_falling_start_returns_and_the_coast_stops_there() -> None:
    report = coast_from(CR, 0.0, FALLING, YEAR)
    assert report.returned and not report.passed and report.complete
    assert report.closest == report.return_radius
    assert np.linalg.norm(report.x[-1, :3]) == pytest.approx(L2_RADIUS, abs=1e-8)
    assert report.return_days == pytest.approx(report.duration_days)
    assert 0.0 < report.return_days < 30.0
    assert str(report) == f"FAIL: Returns after {report.return_days:.0f} days"
    assert report.summary()["return_days"] == report.return_days


def test_with_the_sun_the_same_sealed_coast_comes_back() -> None:
    # The same circular orbit with the Sun. Its Jacobi constant now moves by
    # far more than the 0.14 it starts above L2's value, and within a year the
    # vehicle is back inside: a seal built on the Jacobi constant does not hold.
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    report = coast_from(sun, 0.0, OUTSIDE, YEAR)
    assert report.jacobi is not None
    assert report.jacobi[0] - C_L2 > 0.14
    assert np.ptp(report.jacobi) > 0.14
    assert report.returned and not report.passed
    # Where the coast starts in the Sun's month changes when.
    later = coast_from(sun, 0.25 * sun.sun_period, OUTSIDE, YEAR)
    assert later.returned
    assert abs(later.return_days - report.return_days) > 1.0
    # With the Sun's mass at zero it is the CR3BP again, and stays out.
    assert coast_from(BCR4BP.from_system(sun_scale=0.0), 0.0, OUTSIDE, YEAR).passed


def test_return_radius_is_a_setting_and_required_without_lagrange_points() -> None:
    wide = coast_from(CR, 0.0, OUTSIDE, YEAR, return_radius=1.95)
    assert wide.returned or wide.closest > 1.95
    two_body = TwoBody(1.0)
    with pytest.raises(ValueError, match="return_radius is required"):
        coast_from(two_body, 0.0, [2.0, 0, 0, 0, 0.6, 0], 10.0)
    # An ellipse about a point mass comes back to its periapsis every orbit.
    a = 1.0 / (2.0 / 2.0 - 0.36)
    periapsis = 2.0 * a - 2.0
    kept = coast_from(two_body, 0.0, [2.0, 0, 0, 0, 0.6, 0], 30.0, return_radius=0.9 * periapsis)
    assert kept.passed and kept.jacobi is None
    assert kept.closest == pytest.approx(periapsis, rel=1e-8)
    assert "jacobi" not in kept.rows()[0] and "jacobi_min" not in kept.summary()
    back = coast_from(two_body, 0.0, [2.0, 0, 0, 0, 0.6, 0], 30.0, return_radius=1.1 * periapsis)
    assert back.returned


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="duration"):
        coast_from(CR, 0.0, OUTSIDE, 0.0)
    with pytest.raises(ValueError, match="legs"):
        coast_from(CR, 0.0, OUTSIDE, 1.0, legs=0)
    with pytest.raises(ValueError, match="return_radius must be positive"):
        coast_from(CR, 0.0, OUTSIDE, 1.0, return_radius=-1.0)
    with pytest.raises(ValueError, match="starts inside"):
        coast_from(CR, 0.0, [1.0, 0.2, 0, 0, 0, 0], 1.0)


def test_time_limit_and_progress() -> None:
    updates: list[ProgressUpdate] = []
    report = coast_from(CR, 0.0, OUTSIDE, YEAR, legs=4, progress=updates.append)
    assert [u.done for u in updates] == [1, 2, 3, 4]
    assert updates[-1].total == 4 and "still away" in updates[-1].message
    cut = coast_from(CR, 0.0, OUTSIDE, YEAR, max_seconds=1e-9)
    assert not cut.complete and not cut.passed and not cut.returned
    assert cut.t.size == 1 and cut.closest == pytest.approx(2.0)
    assert cut.verdict.startswith("Not settled")
    assert report.complete


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_coast_on_starts_where_a_solution_ends(mass: bool) -> None:
    # Any solve's result will do; this stands in for one, with and without a
    # mass as the seventh state component.
    vehicle = {"exhaust_velocity_ms": 3000.0} if mass else {}
    problem = escape_problem(**vehicle)
    last = np.append(OUTSIDE, 0.93) if mass else OUTSIDE
    solution = SimpleNamespace(
        problem=problem, t=np.array([0.0, 7.5]), x=np.array([problem.x0, last])
    )
    report = coast_on(solution, days=400.0, legs=2)
    direct = coast_from(CR, 7.5, OUTSIDE, 400.0 * DAY, legs=2)
    assert report.t[0] == 7.5 and report.x.shape[1] == 6
    np.testing.assert_array_equal(report.x[-1], direct.x[-1])
    assert report.duration_days == pytest.approx(400.0)
    # Another model, and a return radius in km.
    sun = BCR4BP.from_system(sun_phase_deg=200.0)
    with_sun = coast_on(solution, days=400.0, model=sun, return_radius_km=5.0e5)
    assert with_sun.return_radius == pytest.approx(5.0e5 / EARTH_MOON.LU_km)
    assert np.abs(with_sun.x[-1] - report.x[-1]).max() > 1e-3
