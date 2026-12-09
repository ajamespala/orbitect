"""Sunlight along a flight, as the viewer shows it."""

from __future__ import annotations

import numpy as np
import pytest

from orbitect.apps.documents import solve_document
from orbitect.apps.missions import Mission, MissionResult, fly, sunlight_along
from orbitect.core.bodies import MOON
from orbitect.core.synodic import mean_sun_phase_deg
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP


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


@pytest.mark.slow
def test_leaving_a_low_lunar_orbit_passes_behind_the_moon() -> None:
    # About ten minutes. On 1 Jan 2027, from the low prograde orbit with a
    # 1,800 km zone: five passes, a little over three hours in shadow.
    result = fly(Mission(start="low_prograde_eastern", keepout_km=1800.0))
    # The delta-v is pinned to catch a regression, not because it is checked:
    # this answer does not pass its feasibility checks yet, since the pass
    # after it does not converge. Refinement once fell back to its first,
    # coarse answer here, at 209.6 m/s and with no passes behind the Moon: the
    # warm pass that holds near the answer before it stalled, and the cheaper
    # answer is reached only by a warm start that ranges farther.
    assert result.delta_v_ms == pytest.approx(102.2, abs=1.0)
    document = solve_document(result)
    sunlight = document["sunlight"]
    assert sunlight["passes"] >= 3
    assert 1.0 < sunlight["shadow_hours"] < 10.0
    assert sunlight["longest_shadow_hours"] <= sunlight["shadow_hours"]
