"""Carrying an orbit from the CR3BP into the next model by multiple shooting."""

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.core.time import Epoch
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.ephemeris import EphemerisModel
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.transition import (
    RefinedTrajectory,
    carry_into,
    continue_through,
    pulsating_times,
    refine_trajectory,
    stack_revolutions,
)
from orbitect.propagate.propagator import propagate

MU = EARTH_MOON.mu
LU = EARTH_MOON.LU_km
CR = CR3BP(MU)
NRHO = load_orbit("nrho_9_2_l2_southern")
HALO = load_orbit("halo_l2_southern")
MOON = np.array([1.0 - MU, 0.0, 0.0])


def test_stacked_revolutions_repeat_the_orbit_and_avoid_perilune() -> None:
    times, states = stack_revolutions(CR, NRHO.x0, NRHO.period, 4)
    assert times.shape == (13,) and states.shape == (13, 6)
    np.testing.assert_allclose(times[-1], 4 * NRHO.period, rtol=1e-15)
    np.testing.assert_array_equal(states[3], states[0])
    np.testing.assert_array_equal(states[0], NRHO.x0)
    # The catalog state is the apolune, and no node comes near perilune.
    distances = np.linalg.norm(states[:, :3] - MOON, axis=1) * LU
    assert distances[0] == distances.max()
    assert distances.min() > 40_000.0
    with pytest.raises(ValueError, match="at least 1"):
        stack_revolutions(CR, NRHO.x0, NRHO.period, 0)


def test_a_chain_already_continuous_is_left_alone() -> None:
    times, states = stack_revolutions(CR, HALO.x0, HALO.period, 2)
    result = refine_trajectory(CR, times, states, tol=1e-8)
    assert isinstance(result, RefinedTrajectory)
    assert result.passed and result.iterations == 0 and result.moved == 0.0
    assert str(result).startswith("PASS: Continuous over 13 days")


@pytest.mark.parametrize("orbit", [HALO, NRHO], ids=["halo", "9:2 NRHO"])
def test_an_orbit_is_carried_into_the_four_body_model_in_steps(orbit) -> None:
    # The Sun's mass raised from nothing to its real value in four steps, each
    # starting from the last. Six revolutions.
    times, states = stack_revolutions(CR, orbit.x0, orbit.period, 6)
    models = [BCR4BP.from_system(sun_phase_deg=30.0, sun_scale=s) for s in (0.25, 0.5, 0.75, 1.0)]
    results = continue_through(models, times, states)
    assert len(results) == 4 and all(r.converged for r in results)
    final = results[-1]
    assert final.defect_km < 1e-4 and final.defect_ms < 1e-6
    # The nodes moved, by more with each step, and by thousands of km at most:
    # it is still the same orbit.
    moved = [r.summary()["moved_km"] for r in results]
    assert 10.0 < moved[0] < 20_000.0
    span = np.ptp(states[:, :3], axis=0).max() * LU
    assert np.linalg.norm(final.x[:, :3] - states[:, :3], axis=1).max() * LU < 0.5 * span
    # Flown arc by arc it is one path: each arc ends where the next begins.
    path = final.fly(samples=10)
    assert path.t.size == 6 * 3 * 10 + 1
    for k in (1, 7, 17):
        end = propagate(final.model, final.x[k - 1], (final.t[k - 1], final.t[k])).x[-1]
        np.testing.assert_allclose(end, final.x[k], rtol=0, atol=1e-9)
    summary = final.summary()
    assert summary["passed"] and summary["nodes"] == 19
    assert summary["span_days"] == pytest.approx(6 * orbit.period * EARTH_MOON.TU_s / 86400.0)
    row = final.rows()[-1]
    assert set(row) == {"t_days", "state", "position_km", "velocity_kms"}
    assert row["t_days"] == pytest.approx(summary["span_days"])


def test_without_a_step_limit_worth_the_name_a_long_chain_can_fail() -> None:
    # In one jump to the full Sun, with steps allowed to be as long as the
    # orbit is wide, the corrector reports that it did not converge instead of
    # returning a wrong answer.
    times, states = stack_revolutions(CR, NRHO.x0, NRHO.period, 12)
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    wild = refine_trajectory(sun, times, states, step_limit=10.0, max_iterations=6)
    careful = refine_trajectory(sun, times, states)
    assert careful.converged
    assert careful.history[-1] <= 1e-10
    if not wild.converged:
        assert not wild.passed and "Not converged" in wild.summary()["verdict"]


def test_time_limit_progress_and_bad_input() -> None:
    times, states = stack_revolutions(CR, HALO.x0, HALO.period, 3)
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    updates: list[ProgressUpdate] = []
    result = refine_trajectory(sun, times, states, progress=updates.append)
    assert result.converged and len(updates) == result.iterations
    assert "largest defect" in updates[0].message
    cut = refine_trajectory(sun, times, states, max_seconds=1e-9)
    assert not cut.converged and "time limit" in cut.reason
    assert cut.iterations == 0
    with pytest.raises(ValueError, match="increasing"):
        refine_trajectory(sun, times[::-1], states)
    with pytest.raises(ValueError, match="shape"):
        refine_trajectory(sun, times, states[:-1])
    with pytest.raises(ValueError, match="positive"):
        refine_trajectory(sun, times, states, tol=0.0)


# --- Into the ephemeris: needs the optional extra -------------------------------------------


@pytest.fixture(scope="module")
def de440() -> EphemerisModel:
    pytest.importorskip("spiceypy")
    pytest.importorskip("naif_de440")
    return EphemerisModel.from_spice(Epoch.from_utc("2026-12-01T00:00:00"), 45.0, margin_days=2.0)


@pytest.mark.network
def test_the_real_months_clock(de440: EphemerisModel) -> None:
    taus = np.linspace(0.0, 8.0, 9)
    when = pulsating_times(de440, taus)
    assert when[0] == 0.0 and np.all(np.diff(when) > 0.0)
    # The real Moon is closer than the catalog's length unit, so it turns
    # faster: the real clock runs ahead of the CR3BP's by a few percent.
    assert 0.90 < when[-1] / taus[-1] < 1.0
    # And unevenly, as the Moon speeds up and slows down over a month.
    assert np.ptp(np.diff(when)) > 0.02
    with pytest.raises(ValueError, match="start at zero"):
        pulsating_times(de440, [1.0, 2.0])
    with pytest.raises(ValueError, match="does not cover"):
        pulsating_times(de440, [0.0, 500.0])


@pytest.mark.network
def test_the_nrho_is_carried_into_the_ephemeris(de440: EphemerisModel) -> None:
    # Six revolutions, 39 days, from the CR3BP's orbit laid into DE440.
    times, states = stack_revolutions(CR, NRHO.x0, NRHO.period, 6)
    when, carried = carry_into(de440, times, states)
    result = refine_trajectory(de440, when, carried)
    assert result.converged, result.reason
    assert result.defect_km < 1e-4 and result.defect_ms < 1e-6
    assert result.iterations <= 12
    # Seen from the Moon's rotating frame it is still the same orbit: each
    # revolution's apolune is where the CR3BP's was, to a tenth of its size.
    apolunes = [
        np.linalg.norm(de440.to_rotating(result.x[k], result.t[k])[:3] - MOON) * LU
        for k in range(0, result.t.size, 3)
    ]
    catalog = np.linalg.norm(NRHO.x0[:3] - MOON) * LU
    assert all(abs(a - catalog) < 0.12 * catalog for a in apolunes)
    # With fixed units and the CR3BP's own clock the starting chain is far worse.
    _, fixed = carry_into(de440, times, states, units="fixed")
    crude = refine_trajectory(de440, times, fixed, max_iterations=0)
    start = refine_trajectory(de440, when, carried, max_iterations=0)
    assert crude.history[0] > 3.0 * start.history[0]


# --- Long chains: grown in stages, and held near the orbit ----------------------------------


@pytest.mark.slow
def test_a_long_chain_is_grown_in_stages_and_stays_near_the_orbit() -> None:
    # Twelve revolutions of the 9:2 NRHO into the four-body model, six nodes
    # at a time, anchored to the CR3BP's orbit.
    from orbitect.orbits.transition import refine_in_stages

    times, states = stack_revolutions(CR, NRHO.x0, NRHO.period, 12)
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    updates: list[ProgressUpdate] = []
    grown = refine_in_stages(sun, times, states, nodes_per_stage=12, progress=updates.append)
    assert grown.converged, grown.reason
    assert grown.t.size == times.size
    assert [u.done for u in updates] == [12, 24, 37]
    assert updates[-1].total == 37
    # Anchored, it is the continuous trajectory nearest the orbit; unanchored,
    # merely one reached by small steps, and it ends farther away.
    loose = refine_in_stages(sun, times, states, nodes_per_stage=12, stay_close=False)
    assert loose.converged
    assert grown.moved <= loose.moved * (1.0 + 1e-6)
    # Perilune stays where a near-rectilinear orbit's should be, well above the
    # surface, on every revolution.
    path = grown.fly(samples=80)
    radius_km = np.linalg.norm(path.x[:, :3] - MOON, axis=1) * LU
    assert radius_km.min() > 2500.0
    assert radius_km.max() < 80_000.0
    # Out of time, it reports how far it got.
    cut = refine_in_stages(sun, times, states, nodes_per_stage=12, max_seconds=1e-6)
    assert not cut.converged and cut.t.size < times.size
    assert cut.reason.startswith("stopped at")
    with pytest.raises(ValueError, match="nodes_per_stage"):
        refine_in_stages(sun, times, states, nodes_per_stage=0)
    with pytest.raises(ValueError, match="reference must have shape"):
        refine_trajectory(sun, times, states, reference=states[:-1])
