"""Sunlight along a flight, as the viewer shows it."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from orbitect.apps.documents import _sunlight_document, solve_document
from orbitect.apps.missions import (
    SHADOW_BELOW,
    Mission,
    MissionResult,
    NoTrajectoryError,
    fly,
    sunlight_along,
)
from orbitect.core.bodies import MOON
from orbitect.core.synodic import mean_sun_phase_deg
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate


def test_behind_the_moon_is_dark_and_in_front_is_lit() -> None:
    mission = Mission()
    sun = BCR4BP.from_system(sun_phase_deg=float(mean_sun_phase_deg(mission.epoch)))
    toward = np.array([float(c) for c in sun.sun_components(0.0)])
    toward /= np.linalg.norm(toward)
    moon = np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])
    step = 2.0 * MOON.radius_km / EARTH_MOON.LU_km
    behind = np.concatenate([moon - step * toward, np.zeros(3)])
    front = np.concatenate([moon + step * toward, np.zeros(3)])
    light = sunlight_along(mission, np.zeros(2), np.array([behind, front]))
    assert light[0] == pytest.approx(0.0, abs=1e-6)
    assert light[1] == pytest.approx(1.0, abs=1e-6)


def test_the_default_escape_says_it_is_in_sunlight(result: MissionResult) -> None:
    sunlight = solve_document(result)["sunlight"]
    assert sunlight["passes"] == 0 and sunlight["shadow_hours"] == 0.0
    assert len(sunlight["fraction"]) == len(solve_document(result)["trajectory"]["t_days"])


def test_a_coast_in_the_low_lunar_orbit_goes_behind_the_moon_each_revolution() -> None:
    # Three revolutions of the low prograde orbit, 143 hours each, coasting. It
    # lies in the plane of the Moon's orbit, as does this model's Sun, so it
    # passes behind the Moon once a revolution. Each pass lasts as long as it
    # takes to cross the Moon's shadow: its diameter over the speed across it,
    # about two hours at 22,000 to 28,000 km.
    orbit = load_orbit("low_prograde_eastern")
    mission = Mission(start="low_prograde_eastern", keepout_km=1800.0)
    t = np.linspace(0.0, 3.0 * orbit.period, 3001)
    x = propagate(CR3BP(EARTH_MOON.mu), orbit.x0, (0.0, float(t[-1])), t_eval=t).x
    days = t * EARTH_MOON.TU_s / 86400.0
    sunlight = _sunlight_document(
        SimpleNamespace(mission=mission), SimpleNamespace(t=t, x=x), days
    )
    assert sunlight["passes"] == 3
    assert sunlight["longest_shadow_hours"] <= sunlight["shadow_hours"]

    dark = sunlight_along(mission, t, x) < SHADOW_BELOW
    edges = np.flatnonzero(np.diff(dark.astype(int)))
    expected = 0.0
    for first, last in zip(edges[::2], edges[1::2], strict=True):
        middle = (first + last) // 2
        offset = x[middle, :3] - np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])
        # Speed relative to the Moon in an inertial frame, across the shadow.
        speed = np.linalg.norm((x[middle, 3:6] + np.cross([0.0, 0.0, 1.0], offset))[:2])
        expected += 2.0 * MOON.radius_km / EARTH_MOON.LU_km / speed * EARTH_MOON.TU_s / 3600.0
    assert sunlight["shadow_hours"] == pytest.approx(expected, rel=0.06)


@pytest.mark.slow
def test_leaving_a_low_lunar_orbit_gives_a_verified_answer_or_says_it_found_none() -> None:
    # With a 1,800 km zone the first answer, on 60 intervals, is no trajectory:
    # between two mesh points it passes inside the Earth. Refinement never
    # returns such an answer. It solves again from the guess with points where
    # that flight was fast; whether that finds a trajectory depends on the
    # machine's arithmetic, as every path through this departure does. Where it
    # does, the answer refines to 483.7 m/s and passes its checks: a local
    # optimum, not the least, since the route search finds 302.9 m/s
    # (tests/optimize/test_search.py). Where it does not, the mission says so
    # in plain words and points to the route search. Never an answer that does
    # not fly.
    mission = Mission(start="low_prograde_eastern", keepout_km=1800.0)
    try:
        result = fly(mission)
    except NoTrajectoryError as error:
        assert error.message.startswith("No trajectory that flies was found")
        assert "route search" in error.message
        return
    assert result.passed
    assert result.delta_v_ms == pytest.approx(483.7, abs=1.0)
    assert result.solution.refinement == ""
