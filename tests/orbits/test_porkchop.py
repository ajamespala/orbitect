"""Porkchop plots: the delta-v of a two-burn transfer over departure and flight times."""

import math

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.orbits.maneuvers import hohmann
from orbitect.orbits.porkchop import porkchop

RATIO, LEAD = 1.5, 0.6
START = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
TARGET = (
    [RATIO * math.cos(LEAD), RATIO * math.sin(LEAD), 0.0],
    [-math.sin(LEAD) / math.sqrt(RATIO), math.cos(LEAD) / math.sqrt(RATIO), 0.0],
)
BEST = hohmann(1.0, RATIO, 1.0)
# Time for the inner vehicle to gain a full turn on the outer one.
SYNODIC = 2.0 * math.pi / (1.0 - RATIO**-1.5)


@pytest.fixture(scope="module")
def grid() -> object:
    seen: list[ProgressUpdate] = []
    chart = porkchop(
        START,
        TARGET,
        1.0,
        np.linspace(0.0, SYNODIC, 61),
        np.linspace(0.6 * BEST.duration, 1.4 * BEST.duration, 21),
        progress=seen.append,
    )
    return chart, seen


def test_the_valley_floor_is_the_hohmann_transfer(grid: tuple) -> None:
    chart, seen = grid
    assert chart.complete and len(seen) == 61 and seen[-1].fraction == 1.0
    best = chart.best()
    # Between coplanar circles nothing with two burns beats Hohmann, and a grid
    # this fine comes within a percent of it.
    assert np.nanmin(chart.delta_v) >= BEST.delta_v * (1.0 - 1e-12)
    assert best["delta_v"] == pytest.approx(BEST.delta_v, rel=1e-2)
    assert best["flight_time"] == pytest.approx(BEST.duration, rel=0.1)
    assert best["departure_delta_v"] + best["arrival_delta_v"] == pytest.approx(best["delta_v"])


def test_leaving_at_the_right_moment_gives_hohmann_exactly() -> None:
    # The target must lead by pi less the angle it covers during the transfer.
    lead = math.pi - BEST.duration * RATIO**-1.5
    departure = ((LEAD - lead) / (1.0 - RATIO**-1.5)) % SYNODIC
    # A hair short of half a turn, where Lambert's problem still defines a plane.
    chart = porkchop(START, TARGET, 1.0, [departure], [0.9999 * BEST.duration])
    assert chart.delta_v[0, 0] == pytest.approx(BEST.delta_v, rel=1e-6)
    assert chart.departure_delta_v[0, 0] == pytest.approx(BEST.burns[0], rel=1e-3)
    assert chart.prograde[0, 0]


def test_going_the_other_way_round_costs_far_more(grid: tuple) -> None:
    chart, _ = grid
    times = (chart.departures[::20], chart.flight_times[::10])
    forward = porkchop(START, TARGET, 1.0, *times, directions="prograde")
    backward = porkchop(START, TARGET, 1.0, *times, directions="retrograde")
    both = porkchop(START, TARGET, 1.0, *times)
    assert np.all(backward.delta_v > forward.delta_v)
    np.testing.assert_allclose(both.delta_v, forward.delta_v)
    assert forward.prograde.all() and not backward.prograde.any()


def test_results_come_as_plain_data(grid: tuple) -> None:
    chart, _ = grid
    rows = chart.rows(velocity_ms=1e3, time_days=2.0)
    assert len(rows) == int(np.isfinite(chart.delta_v).sum())
    first = rows[0]
    assert first["arrival_days"] == pytest.approx(first["departure_days"] + first["flight_days"])
    assert first["delta_v_ms"] == pytest.approx(
        first["departure_delta_v_ms"] + first["arrival_delta_v_ms"]
    )
    summary = chart.summary(velocity_ms=1e3, time_days=2.0)
    assert summary["cells"] == 61 * 21 and summary["transfers"] == len(rows)
    assert summary["best_delta_v_ms"] == pytest.approx(1e3 * chart.best()["delta_v"])
    assert summary["best_flight_days"] == pytest.approx(2.0 * chart.best()["flight_time"])


def test_limits_and_bad_inputs() -> None:
    cut = porkchop(START, TARGET, 1.0, np.linspace(0.0, 5.0, 400), [2.0, 3.0], max_seconds=1e-4)
    assert not cut.complete and np.isnan(cut.delta_v).any()
    assert cut.summary()["complete"] is False
    with pytest.raises(ValueError, match="positive"):
        porkchop(START, TARGET, 1.0, [0.0], [0.0])
    with pytest.raises(ValueError, match="directions"):
        porkchop(START, TARGET, 1.0, [0.0], [1.0], directions="up")
    # Leaving and arriving at the same place half a turn apart has no plane: no transfer.
    opposite = ([-RATIO, 0.0, 0.0], [0.0, -1.0 / math.sqrt(RATIO), 0.0])
    empty = porkchop(START, opposite, 1.0, [0.0], [2.0 * math.pi * RATIO**1.5])
    assert not np.isfinite(empty.delta_v).any()
    with pytest.raises(ValueError, match="no cell"):
        empty.best()
