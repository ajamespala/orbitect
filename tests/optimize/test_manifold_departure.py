"""Low-energy departures aimed by the unstable manifold, checked by flight."""

import dataclasses
import math
import time

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.optimize import ScanError
from orbitect.optimize.departure import Aim, DepartureMap, map_departures
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate
from orbitect.verify.benchmarks import escape_problem

DAY = float(units.days_to_nd(1.0))
MS = float(units.velocity_to_nd(1e-3))  # one metre per second
HALO = load_orbit("halo_l2_southern")
CR = CR3BP(EARTH_MOON.mu)
KEEPOUT_KM = 62_112.0


@pytest.fixture(scope="module")
def halo_map() -> DepartureMap:
    """Departures from the reference halo with no keepout sphere, up to 150 days."""
    return map_departures(escape_problem(keepout_km=None, max_days=150), HALO.period)


@pytest.fixture(scope="module")
def small_lyapunov():  # type: ignore[no-untyped-def]
    """An L2 Lyapunov orbit small enough to stay outside the keepout sphere."""
    family = compute_family(
        "lyapunov", libration_point=2, max_members=9, step=0.002, max_step=0.006, stability=False
    )
    assert family.closest_approach_km()[8] > KEEPOUT_KM
    return family[8]


# --- The map -----------------------------------------------------------------------


def test_map_covers_one_revolution_of_growth_on_each_side(halo_map: DepartureMap) -> None:
    amplitudes = halo_map.amplitudes
    assert amplitudes.size == 60
    assert np.all(amplitudes[:30] > 0.0) and np.all(amplitudes[30:] < 0.0)
    growth = halo_map.frame.growth
    assert growth == pytest.approx(1.833928, rel=1e-6)
    # From the offset of 0.01 down to it divided by the growth, evenly in logarithm.
    sizes = np.abs(amplitudes[:30])
    assert sizes.max() < 1e-2 < sizes.max() * growth ** (1 / 30)
    assert sizes.max() / sizes.min() == pytest.approx(growth ** (29 / 30))
    np.testing.assert_allclose(np.diff(np.log(sizes)), -math.log(growth) / 30)
    np.testing.assert_allclose(amplitudes[30:], -amplitudes[:30])
    assert halo_map.offset == pytest.approx(1e-2)
    assert halo_map.max_coast == pytest.approx(150 * DAY)


def test_about_a_quarter_of_what_leaves_the_halo_escapes(halo_map: DepartureMap) -> None:
    # The scan of Phase 2 found that about a quarter of its burns escaped
    # outward. The map says why: that is the share of the manifold that does.
    reached = halo_map.reached
    assert reached.sum() == 15
    assert set(halo_map.outcomes) <= {"reached", "timeout", "Moon surface"}
    # Arrivals come in runs of neighboring amplitudes, not one by one.
    runs = np.flatnonzero(np.diff(reached.astype(int)) == 1).size + int(reached[0])
    assert runs <= 5
    quickest = halo_map.coast_times[reached].min() / DAY
    assert quickest == pytest.approx(59.0, abs=1.0)

    text = str(halo_map)
    assert "15 of 60 trajectories that leave the orbit arrive" in text
    assert "each tenfold smaller burn takes 24.4 days longer" in text
    rows = halo_map.rows()
    assert len(rows) == 60
    assert set(rows[0]) == {"amplitude", "outcome", "coast_days", "burn_ms"}
    assert rows[0]["burn_ms"] == pytest.approx(
        abs(halo_map.amplitudes[0]) / halo_map.frame.gain.max() / halo_map.frame.growth / MS
    )


def test_family_slopes_match_a_flown_kick(halo_map: DepartureMap) -> None:
    # A burn moves the spacecraft beside a neighboring orbit of the family, whose
    # growth differs. For this halo the growth's logarithm falls by 44 per unit of
    # Jacobi constant.
    assert halo_map.growth_slope == pytest.approx(-43.8, abs=0.5)
    assert halo_map.period_slope == pytest.approx(-12.05, abs=0.1)
    # Fly a 14 mm/s kick at perilune and read the amplitude five passes on. The
    # plain law overstates it by 0.66 percent; with the neighbor's growth the
    # mismatch is 0.32 percent the other way. What is left is of the size of
    # reading the amplitude against the original orbit instead of the neighbor.
    frame = halo_map.frame
    best = int(np.argmax(frame.gain))
    burn = 0.0136 * MS * frame.best_push[best]
    state = frame.states[best].copy()
    state[3:] += burn
    passes = 5
    elapsed = passes * frame.period - frame.times[best]
    end = propagate(CR, state, (0.0, elapsed)).x[-1]
    measured = frame.amplitude(0, end - HALO.x0)
    start = frame.gain[best] * 0.0136 * MS
    turns = elapsed / frame.period
    plain = start * frame.growth**turns * (-1.0) ** passes
    growth, period = halo_map._after_burn(float(frame.times[best]), burn)
    corrected = start * growth**turns * (-1.0) ** passes
    assert measured / plain - 1.0 == pytest.approx(-0.0066, abs=0.001)
    assert abs(measured / corrected - 1.0) < 0.6 * abs(measured / plain - 1.0)
    assert growth < frame.growth
    assert period < frame.period


# --- Aims against flight -----------------------------------------------------------


@pytest.mark.parametrize(("limit_days", "burn_ms"), [(150, 0.0007), (120, 0.0136)])
def test_smallest_aim_arrives_when_theory_says(
    halo_map: DepartureMap, limit_days: int, burn_ms: float
) -> None:
    aim = halo_map.aims(limit_days * DAY)[0]
    assert isinstance(aim, Aim)
    assert aim.delta_v / MS == pytest.approx(burn_ms, rel=0.05)
    # The burn is made at perilune, along or against the velocity.
    assert aim.wait / DAY == pytest.approx(3.216, abs=0.03)
    assert abs(aim.direction[1]) > 0.999
    assert aim.flight_time <= limit_days * DAY
    assert halo_map.predict(aim.wait, aim.direction, aim.delta_v) == (
        "reached",
        pytest.approx(aim.flight_time),
    )
    flown = halo_map.fly(aim, limit_days * DAY)
    assert flown.reached
    # Theory and flight agree on the arrival to within a day. Measured 0.5 and 0.0.
    assert flown.flight_time == pytest.approx(aim.flight_time, abs=1.0 * DAY)
    assert flown.delta_v == aim.delta_v


def test_trade_beats_the_scanned_and_shrunk_burns(halo_map: DepartureMap) -> None:
    scan = halo_map.trade(np.array([100, 120, 150]) * DAY)
    rows = scan.rows(scan.candidates)  # in the order of the limits
    assert [row["outcome"] for row in rows] == ["reached"] * 3
    burns = [row["delta_v_ms"] for row in rows]
    for row, limit in zip(rows, (100, 120, 150), strict=True):
        assert row["flight_days"] <= limit
        assert row["burn_start_days"] == pytest.approx(3.216, abs=0.03)
    # Searching one burn at a time through the propagator, Phase 3 found 0.39,
    # 0.10 and 0.003 m/s for these three limits. Aimed by the manifold: 0.095,
    # 0.014 and 0.0007.
    assert burns[0] == pytest.approx(0.095, rel=0.1)
    assert burns[1] == pytest.approx(0.0136, rel=0.1)
    assert burns[2] == pytest.approx(0.0007, rel=0.1)
    # Tenfold for every 24.4 days: between 120 and 150 days, 30 days apart, the
    # line predicts a factor of 17.
    assert burns[1] / burns[2] == pytest.approx(10.0 ** (30.0 / 24.4), rel=0.3)
    assert scan.problem is halo_map.problem


def test_large_burns_are_outside_the_theory(halo_map: DepartureMap) -> None:
    # The high-thrust end. A direct exit takes hundreds of m/s; nothing the map
    # holds describes that, and it says so instead of guessing.
    assert halo_map.largest_burn / MS == pytest.approx(0.43, abs=0.03)
    velocity = [0.0, -1.0, 0.0]
    assert halo_map.predict(3.2 * DAY, velocity, 250.0 * MS) == (
        "beyond the linear range",
        math.inf,
    )
    assert halo_map.predict(3.2 * DAY, velocity, 5.0 * MS)[0] == "beyond the linear range"
    # Flights too short for the growing mode to do the work have no aim.
    assert halo_map.aims(60 * DAY) == []
    assert len(halo_map.trade([60 * DAY]).candidates) == 0
    # A burn at right angles to the adjoint excites nothing.
    frame = halo_map.frame
    across = np.cross(frame.best_push[0], [0.0, 0.0, 1.0])
    assert abs(frame.best_push[0] @ across) < 1e-12
    weak = halo_map.predict(0.0, across, 1e-3 * MS)
    strong = halo_map.predict(0.0, frame.best_push[0], 1e-3 * MS)
    # It takes far longer to grow to the map than the same burn well aimed.
    assert weak[1] > strong[1] + 5.0 * frame.period
    # And the stored orbit's own rounding sets a floor far below anything flyable.
    assert 0.0 < halo_map.smallest_burn / MS < 1e-5


def test_the_same_aim_flown_with_the_vehicles_mass(halo_map: DepartureMap) -> None:
    # The map is unpowered motion, so it does not depend on the vehicle. Fly its
    # aim with one 1 N engine on 1,000 kg at 3,000 m/s, mass in the model.
    heavy = escape_problem(
        keepout_km=None, max_days=150, exhaust_velocity_ms=3000, single_thruster=True
    )
    with_mass = dataclasses.replace(halo_map, problem=heavy)
    aim = with_mass.aims(120 * DAY)[0]
    flown = with_mass.fly(aim, 120 * DAY)
    assert flown.reached
    assert flown.flight_time == pytest.approx(
        halo_map.fly(aim, 120 * DAY).flight_time, abs=0.2 * DAY
    )
    # 14 mm/s on 1,000 kg at 3,000 m/s: 4.5 grams of propellant, a 14-second burn.
    propellant_kg = 1000.0 * (1.0 - math.exp(-aim.delta_v / MS / 3000.0))
    assert propellant_kg == pytest.approx(0.0045, rel=0.05)
    assert flown.burn_time / DAY * 86400.0 == pytest.approx(14.0, abs=1.0)


# --- With the keepout sphere ----------------------------------------------------


def test_with_the_keepout_sphere_nothing_that_leaves_the_halo_arrives() -> None:
    sealed = map_departures(escape_problem(max_days=150), HALO.period, samples=8)
    assert set(sealed.outcomes) == {"Lunar keepout"}
    assert not sealed.reached.any()
    # Every one is inside the sphere within a day and a half.
    assert sealed.coast_times.max() < 1.5 * DAY
    assert sealed.aims(150 * DAY) == []
    with pytest.raises(ScanError, match="16 ended as 'Lunar keepout'"):
        sealed.trade([150 * DAY])
    assert "0 of 16" in str(sealed)


def test_a_small_l2_lyapunov_orbit_can_be_left_outside_the_sphere(small_lyapunov) -> None:  # type: ignore[no-untyped-def]
    orbit = small_lyapunov
    problem = escape_problem(orbit=orbit, keepout_km=KEEPOUT_KM, max_days=120)
    departures = map_departures(problem, orbit.period, samples=12)
    # The orbit grows more than a thousand times a revolution.
    assert departures.frame.growth > 1400.0
    # Everything that leaves on the far side of the orbit from the Moon escapes
    # without entering the sphere; everything on the near side enters it.
    assert departures.outcomes[:12] == ("reached",) * 12
    assert departures.outcomes[12:] == ("Lunar keepout",) * 12

    scan = departures.trade([60 * DAY, 80 * DAY])
    rows = scan.rows(scan.candidates)  # in the order of the limits
    assert [row["outcome"] for row in rows] == ["reached", "reached"]
    # Within 60 days for 1.5 mm/s, and within 80 for less than a micrometre per
    # second: below anything a spacecraft could deliver or measure.
    assert rows[0]["delta_v_ms"] == pytest.approx(0.0015, rel=0.2)
    assert rows[0]["flight_days"] <= 60.0
    assert rows[1]["delta_v_ms"] < 1e-5
    # Flown with the sphere as a path constraint, so it never went inside.
    aim = departures.aims(60 * DAY)[0]
    flown = departures.fly(aim, 60 * DAY)
    assert flown.reached
    assert flown.flight_time == pytest.approx(aim.flight_time, abs=0.2 * DAY)

    # Without the sphere the far side is unchanged: the rule costs nothing here.
    free = map_departures(
        escape_problem(orbit=orbit, keepout_km=None, max_days=120), orbit.period, samples=12
    )
    assert free.outcomes[:12] == ("reached",) * 12
    np.testing.assert_allclose(free.coast_times[:12], departures.coast_times[:12], rtol=1e-6)


# --- Refusals ----------------------------------------------------------------------


def test_bad_requests_are_refused() -> None:
    problem = escape_problem(keepout_km=None, max_days=150)
    with pytest.raises(ValueError, match="terminal constraint"):
        map_departures(problem.replace(terminal=()), HALO.period)
    with pytest.raises(ValueError, match="departure window"):
        map_departures(escape_problem(keepout_km=None, free_departure=True), HALO.period)
    with pytest.raises(ValueError, match="does not return to itself"):
        map_departures(problem, 0.9 * HALO.period)
    with pytest.raises(ValueError, match="samples"):
        map_departures(problem, HALO.period, samples=0)
    with pytest.raises(ValueError, match="offset"):
        map_departures(problem, HALO.period, offset=0.0)
    stable = escape_problem(orbit="distant_retrograde", keepout_km=None)
    with pytest.raises(ValueError, match="no single growing direction"):
        map_departures(stable, load_orbit("distant_retrograde").period)


# --- Progress and time limits ------------------------------------------------------


def test_map_reports_each_trajectory_and_stops_at_its_limit() -> None:
    problem = escape_problem(keepout_km=None, max_days=150)
    seen: list[ProgressUpdate] = []
    small = map_departures(problem, HALO.period, samples=2, progress=seen.append)
    assert small.complete
    assert [update.done for update in seen] == [1, 2, 3, 4]
    assert all(update.total == 4 for update in seen)
    assert seen[-1].message == f"departure 4: {small.outcomes[-1]}"

    def slow(update: ProgressUpdate) -> None:
        time.sleep(0.5)

    part = map_departures(problem, HALO.period, samples=6, max_seconds=1.0, progress=slow)
    assert not part.complete
    # Every amplitude is still listed; those not reached say so and are never aimed at.
    assert part.amplitudes.size == 12
    not_flown = [outcome == "not flown" for outcome in part.outcomes]
    assert 0 < sum(not_flown) < 12
    assert not part.reached[np.array(not_flown)].any()
    assert all(aim.amplitude in part.amplitudes[part.reached] for aim in part.aims(150 * DAY))
