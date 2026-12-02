"""Invariant manifolds: the frame that moves with an orbit, and the tubes that leave it."""

import math
import time

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.manifolds import (
    FloquetFrame,
    SphereRegion,
    floquet_frame,
    fly_to_regions,
    manifold,
)
from orbitect.propagate import propagate

from orbits_support import CR, MOON_CENTER

HALO = load_orbit("halo_l2_southern")
LYAPUNOV = load_orbit("lyapunov_l1")
MM_S = float(units.velocity_to_nd(1e-6))  # one millimetre per second
MIRROR = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])


class Ball:
    """The inside of a sphere, or with ``outside`` the space around it."""

    def __init__(
        self, name: str, center: np.ndarray, radius: float, outside: bool = False
    ) -> None:
        self.name = name
        self.center = np.asarray(center, dtype=float)
        self.radius = radius
        self.sign = -1.0 if outside else 1.0

    def margin(self, x: np.ndarray) -> np.ndarray:
        distance = np.linalg.norm(np.asarray(x)[..., :3] - self.center, axis=-1)
        return np.asarray(self.sign * (self.radius - distance))


@pytest.fixture(scope="module")
def halo_frame() -> FloquetFrame:
    return floquet_frame(CR, HALO.x0, HALO.period, samples=240)


# --- The frame ---------------------------------------------------------------------


def test_frame_directions_are_consistent_all_the_way_round(halo_frame: FloquetFrame) -> None:
    frame = halo_frame
    assert frame.multiplier == pytest.approx(-1.833928, rel=1e-6)
    assert frame.growth == pytest.approx(1.833928, rel=1e-6)
    assert frame.period == HALO.period
    assert frame.times[0] == 0.0 and frame.times[-1] < HALO.period
    np.testing.assert_allclose(frame.states[0], HALO.x0)
    # At phase 0 the directions are the unit vectors from the stability analysis.
    mode = frame.stability.dominant
    np.testing.assert_allclose(frame.growing[0], mode.unstable)
    np.testing.assert_allclose(frame.decaying[0], mode.stable)
    # The adjoint reads the growing amplitude and nothing else: 1 on the growing
    # direction, 0 on the decaying one and 0 on a shift along the orbit.
    # Measured 1e-13, 1e-7 and 3e-12.
    np.testing.assert_allclose(np.sum(frame.adjoint * frame.growing, axis=1), 1.0, atol=1e-10)
    assert np.abs(np.sum(frame.adjoint * frame.decaying, axis=1)).max() < 1e-5
    flow = np.array([CR.rhs(0.0, state) for state in frame.states])
    assert np.abs(np.sum(frame.adjoint * flow, axis=1)).max() < 1e-9


def test_decaying_direction_is_the_backward_carried_one(halo_frame: FloquetFrame) -> None:
    # Carried forward with the state transition matrix instead, the decaying
    # direction comes out the same on this mildly unstable orbit. Measured 8e-11.
    frame = halo_frame
    flown = propagate(CR, HALO.x0, (0.0, frame.times[-1]), t_eval=frame.times, stm=True)
    assert flown.stm is not None
    carried = np.einsum("kij,j->ki", flown.stm, frame.decaying[0])
    carried *= (frame.growth ** (frame.times / frame.period))[:, None]
    scale = np.abs(frame.decaying).max(axis=1, keepdims=True)
    assert np.abs(carried - frame.decaying).max() < 1e-8 * scale.max()


def test_best_push_is_along_the_velocity_at_the_closest_pass(halo_frame: FloquetFrame) -> None:
    frame = halo_frame
    gain = frame.gain
    best = int(np.argmax(gain))
    distance = np.linalg.norm(frame.states[:, :3] - MOON_CENTER, axis=1)
    # A burn does the most where the spacecraft is fastest: at perilune, day 3.22.
    assert abs(best - int(np.argmin(distance))) <= 1
    assert units.time_to_days(frame.times[best]) == pytest.approx(3.216, abs=0.03)
    velocity = frame.states[best, 3:] / np.linalg.norm(frame.states[best, 3:])
    assert abs(frame.best_push[best] @ velocity) > 0.999
    # There it starts 2.86 times the amplitude that the best burn at apolune does.
    assert gain[best] / gain[0] == pytest.approx(2.86, abs=0.02)
    # At apolune the best burn is mostly along +x, and only a third of it is
    # along the velocity.
    start_velocity = HALO.x0[3:] / np.linalg.norm(HALO.x0[3:])
    assert abs(frame.best_push[0] @ start_velocity) == pytest.approx(0.33, abs=0.01)
    assert abs(frame.best_push[0, 0]) == pytest.approx(0.94, abs=0.01)
    np.testing.assert_allclose(np.linalg.norm(frame.best_push, axis=1), 1.0)

    rows = frame.rows()
    assert len(rows) == 240
    assert rows[best]["gain"] == 1.0
    assert rows[best]["phase_days"] == pytest.approx(3.216, abs=0.03)
    assert set(rows[0]) == {"phase_days", "state", "gain", "best_push"}


@pytest.mark.parametrize("phase_days", [0.0, 1.6, 3.22, 4.0, 5.4])
def test_a_flown_kick_grows_as_the_frame_says(halo_frame: FloquetFrame, phase_days: float) -> None:
    # Kick the spacecraft by 1 mm/s along the best direction, fly it with no
    # linear theory, and read the amplitude at passes of the starting point.
    frame = halo_frame
    period = frame.period
    k = int(np.argmin(np.abs(frame.times - float(units.days_to_nd(phase_days)))))
    kick = MM_S * frame.best_push[k]
    start = frame.amplitude(k, np.concatenate([np.zeros(3), kick]))
    assert start == pytest.approx(frame.gain[k] * MM_S)
    state = frame.states[k].copy()
    state[3:] += kick
    for passes in (1, 3):
        elapsed = passes * period - frame.times[k]
        end = propagate(CR, state, (0.0, elapsed)).x[-1]
        measured = frame.amplitude(0, end - HALO.x0)
        # The multiplier is negative, so the deviation is on the other side at
        # odd passes. Measured within 3e-4, worst for the kick at perilune.
        expected = frame.amplitude_after(start, elapsed) * (-1.0) ** passes
        assert measured == pytest.approx(expected, rel=1e-3)


def test_frame_of_an_orbit_with_two_growing_modes() -> None:
    # The L1 Lyapunov orbit grows 107 times a revolution on one side, and 5.8
    # times while switching sides in a second mode.
    fast = floquet_frame(CR, LYAPUNOV.x0, LYAPUNOV.period, samples=60)
    assert fast.multiplier == pytest.approx(107.33, rel=1e-4)
    slow = floquet_frame(CR, LYAPUNOV.x0, LYAPUNOV.period, samples=60, mode=1)
    assert slow.multiplier == pytest.approx(-5.776, rel=1e-3)
    for frame in (fast, slow):
        np.testing.assert_allclose(np.sum(frame.adjoint * frame.growing, axis=1), 1.0, atol=1e-8)
    # A flown kick of 0.01 mm/s at the start, read one pass later, when it has
    # grown 107 times. A 1 mm/s kick is already 4 percent off the linear law by
    # then on this orbit.
    kick = 0.01 * MM_S * fast.best_push[0]
    state = np.array(LYAPUNOV.x0)
    state[3:] += kick
    end = propagate(CR, state, (0.0, LYAPUNOV.period)).x[-1]
    expected = fast.gain[0] * 0.01 * MM_S * fast.multiplier
    assert fast.amplitude(0, end - LYAPUNOV.x0) == pytest.approx(expected, rel=2e-3)


def test_frame_refuses_orbits_with_nothing_to_follow() -> None:
    stable = load_orbit("distant_retrograde")
    with pytest.raises(ValueError, match="no single growing direction"):
        floquet_frame(CR, stable.x0, stable.period)
    with pytest.raises(ValueError, match="samples"):
        floquet_frame(CR, HALO.x0, HALO.period, samples=0)
    one = floquet_frame(CR, HALO.x0, HALO.period, samples=1)
    assert one.times.tolist() == [0.0]


# --- Flying to regions -------------------------------------------------------------


def test_fly_to_regions_reports_how_a_flight_ends() -> None:
    start = np.array(HALO.x0)
    near = Ball("Near the start", start[:3], 0.02)
    far = Ball("Far from the start", start[:3], 0.02, outside=True)
    # Leaving a region it must stay in.
    outcome, flown = fly_to_regions(CR, start, 5.0, stay_in=[near])
    assert outcome == "Near the start"
    assert np.linalg.norm(flown.x[-1, :3] - start[:3]) == pytest.approx(0.02, abs=1e-9)
    # Arriving in a region it is aiming for.
    outcome, flown = fly_to_regions(CR, start, 5.0, reach=[far])
    assert outcome == "reached"
    assert 0.0 < flown.t[-1] < 1.0
    # Running out of time, forward and backward.
    outcome, flown = fly_to_regions(CR, start, 0.01, reach=[far])
    assert outcome == "timeout" and flown.t[-1] == pytest.approx(0.01)
    outcome, flown = fly_to_regions(CR, start, -0.01, stay_in=[near])
    assert outcome == "timeout" and flown.t[-1] == pytest.approx(-0.01)
    # Already there, or already out, at the start.
    assert fly_to_regions(CR, start, 1.0, reach=[near])[0] == "reached"
    outcome, flown = fly_to_regions(CR, start, 1.0, stay_in=[far])
    assert outcome == "Far from the start" and flown.t[-1] == 0.0
    # With nothing to stop it, it flies the whole time.
    assert fly_to_regions(CR, start, 0.3)[0] == "timeout"


def test_sphere_region_is_the_outside_of_a_sphere_unless_told_otherwise() -> None:
    outside = SphereRegion("Keepout", [1.0, 0.0, 0.0], 0.5)
    inside = SphereRegion("Goal", [1.0, 0.0, 0.0], 0.5, inside=True)
    states = np.array([[1.0, 0.0, 0.0, 9.0, 9.0, 9.0], [3.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(outside.margin(states), [-0.5, 1.5])
    np.testing.assert_allclose(inside.margin(states), [0.5, -1.5])
    assert outside.margin(states[1]) == pytest.approx(1.5)
    # It works wherever regions are asked for.
    outcome, _ = fly_to_regions(
        CR, HALO.x0, 1.0, stay_in=[SphereRegion("Near", HALO.x0[:3], 0.01, inside=True)]
    )
    assert outcome == "Near"


# --- Manifolds ---------------------------------------------------------------------


def test_unstable_manifold_leaves_the_orbit_at_its_own_jacobi_constant() -> None:
    tube = manifold(CR, LYAPUNOV.x0, LYAPUNOV.period, duration=1.5 * LYAPUNOV.period, starts=12)
    assert tube.kind == "unstable"
    assert len(tube) == 24
    assert set(tube.sides.tolist()) == {1, -1}
    assert tube.outcomes == ("timeout",) * 24
    step = 50.0 / EARTH_MOON.LU_km
    orbit_constant = float(CR.jacobi_constant(LYAPUNOV.x0))
    # The start beside the orbit's own starting state is 50 km of position away.
    assert np.linalg.norm(tube.starts[0, :3] - LYAPUNOV.x0[:3]) == pytest.approx(step, rel=1e-9)
    amplitude = step / np.linalg.norm(tube.frame.growing[0, :3])
    for k in range(len(tube)):
        on_orbit = tube.frame.states[k // 2]
        # Every start is at the same amplitude along the growing direction.
        offset = tube.starts[k] - on_orbit
        np.testing.assert_allclose(
            offset, tube.sides[k] * amplitude * tube.frame.growing[k // 2], atol=1e-15
        )
        # The growing direction keeps the Jacobi constant to first order, so the
        # tube has the orbit's own value up to the square of the step.
        flown = tube.trajectories[k]
        size = float(offset @ offset)
        assert abs(float(CR.jacobi_constant(flown.x[0])) - orbit_constant) < 10.0 * size
        assert np.ptp(CR.jacobi_constant(flown.x)) < 1e-9
    # After a revolution and a half every trajectory is well away from the orbit:
    # in position and velocity together, at least twenty times further than it began.
    times = np.linspace(0.0, LYAPUNOV.period, 2000)
    orbit = propagate(CR, LYAPUNOV.x0, (0.0, LYAPUNOV.period), t_eval=times)
    for k, flown in enumerate(tube.trajectories):
        began = np.linalg.norm(tube.starts[k] - tube.frame.states[k // 2])
        gap = np.linalg.norm(orbit.x - flown.x[-1], axis=1).min()
        assert gap > 20.0 * began
    assert tube.flight_times == pytest.approx(1.5 * LYAPUNOV.period)

    rows = tube.rows()
    assert len(rows) == 24
    assert rows[1]["side"] == -1 and rows[1]["outcome"] == "timeout"
    assert rows[2]["phase_days"] == pytest.approx(LYAPUNOV.period_days / 12)
    nearest = tube.closest_approach_km(MOON_CENTER)
    assert nearest.shape == (24,) and nearest.min() > 0.0


def test_stable_manifold_mirrors_the_unstable_one() -> None:
    # The orbit starts on the x-z plane moving straight across it, so running
    # time backward mirrors it in that plane. The trajectories that arrive are
    # then the mirror images of those that leave.
    options = {"duration": 0.5 * LYAPUNOV.period, "starts": 8, "sides": (1,)}
    leaving = manifold(CR, LYAPUNOV.x0, LYAPUNOV.period, kind="unstable", **options)
    arriving = manifold(CR, LYAPUNOV.x0, LYAPUNOV.period, kind="stable", **options)
    assert arriving.kind == "stable"
    # Flown backward: times run down from zero.
    assert all(flown.t[-1] < 0.0 for flown in arriving.trajectories)
    for k in range(1, 8):
        twin = leaving.trajectories[8 - k]
        mirrored = twin.x[-1] * MIRROR
        ends = [arriving.trajectories[k].x[-1], manifold_other_side(arriving, k)]
        # Measured 2e-9 for the nearer side.
        assert min(np.abs(end - mirrored).max() for end in ends) < 1e-6


def manifold_other_side(arriving: object, k: int) -> np.ndarray:
    """End of the stable trajectory at phase k stepped off the other way."""
    other = manifold(
        CR,
        LYAPUNOV.x0,
        LYAPUNOV.period,
        kind="stable",
        duration=0.5 * LYAPUNOV.period,
        starts=8,
        sides=(-1,),
    )
    return other.trajectories[k].x[-1]


def test_manifold_flights_end_at_regions() -> None:
    # The halo's manifold against a sphere it must stay out of: every trajectory
    # starts beside an orbit that itself dips inside, so each ends there.
    keepout = Ball("Keepout", MOON_CENTER, 62_112.0 / EARTH_MOON.LU_km, outside=True)
    tube = manifold(
        CR, HALO.x0, HALO.period, duration=HALO.period, starts=6, sides=(1,), stay_in=[keepout]
    )
    assert set(tube.outcomes) == {"Keepout"}
    assert tube.flight_times.max() < HALO.period
    # Starts beside the part of the orbit inside the sphere end at once. The
    # others fly until they reach it.
    flew = tube.flight_times > 0.0
    assert flew.any() and not flew.all()
    ends = np.array([flown.x[-1, :3] for flown in tube.trajectories])
    reached_at = np.linalg.norm(ends - MOON_CENTER, axis=1) * EARTH_MOON.LU_km
    np.testing.assert_allclose(reached_at[flew], 62_112.0, atol=0.01)


def test_manifold_refuses_bad_requests() -> None:
    for options, message in (
        ({"kind": "center"}, "kind"),
        ({"duration": 0.0}, "duration"),
        ({"offset_km": 0.0}, "offset_km"),
        ({"sides": (2,)}, "sides"),
        ({"sides": ()}, "sides"),
    ):
        settings = {"duration": 1.0, **options}
        with pytest.raises(ValueError, match=message):
            manifold(CR, HALO.x0, HALO.period, **settings)  # type: ignore[arg-type]
    assert math.isfinite(floquet_frame(CR, HALO.x0, HALO.period, samples=4).gain.max())


# --- Progress and time limits ------------------------------------------------------


def test_manifold_reports_each_trajectory_and_stops_at_its_limit() -> None:
    seen: list[ProgressUpdate] = []
    tube = manifold(CR, HALO.x0, HALO.period, duration=1.0, starts=4, progress=seen.append)
    assert tube.complete
    assert [update.done for update in seen] == list(range(1, 9))
    assert all(update.total == 8 for update in seen)
    assert seen[-1].message == "trajectory 8 of 8: timeout"

    def slow(update: ProgressUpdate) -> None:
        time.sleep(0.05)

    part = manifold(
        CR, HALO.x0, HALO.period, duration=1.0, starts=20, max_seconds=0.2, progress=slow
    )
    assert not part.complete
    assert 0 < len(part) < 40
    # Each one flown has an outcome, a start and a flight, as in a full tube.
    assert len(part.outcomes) == len(part.trajectories) == part.starts.shape[0] == len(part)
    assert len(part.rows()) == len(part)


def test_a_step_cap_gives_paths_dense_enough_to_draw() -> None:
    # Left alone the integrator stores a state every several hours on a quiet
    # coast. With a cap the same trajectories come back with a point at least
    # that often, ending in the same place.
    settings = {"kind": "unstable", "duration": 3.0, "starts": 3, "sides": (1,)}
    coarse = manifold(CR, HALO.x0, HALO.period, **settings)
    fine = manifold(CR, HALO.x0, HALO.period, max_step=0.02, **settings)
    for a, b in zip(coarse.trajectories, fine.trajectories, strict=True):
        assert np.diff(b.t).max() <= 0.02 * (1 + 1e-12)
        assert b.t.size > a.t.size
        np.testing.assert_allclose(b.x[-1], a.x[-1], rtol=0, atol=1e-7)
    outcome, flown = fly_to_regions(CR, HALO.x0, 1.0, max_step=0.01)
    assert outcome == "timeout" and np.diff(flown.t).max() <= 0.01 * (1 + 1e-12)
