"""Station-keeping and the mission budget, as the viewer poses and shows them."""

from __future__ import annotations

import json

import pytest

from orbitect.apps.documents import budget_document, keeping_document, leg_document
from orbitect.apps.missions import (
    KEEPING_ORBITS,
    MissionError,
    budget,
    insertion_leg,
    keep_station,
    make_leg,
)


@pytest.fixture(scope="module")
def short_run():
    # One trial of two revolutions on the Gateway's orbit: a few seconds.
    return keep_station(trials=1, revolutions=2)


def test_a_station_keeping_run_reads_in_m_s_days_and_kg(short_run) -> None:
    document = keeping_document(short_run)
    assert document["schema"] == "orbitect.keeping/1"
    assert document["label"] == KEEPING_ORBITS["nrho_9_2_l2_southern"]
    summary = document["summary"]
    assert summary["check"] in ("pass", "fail") and summary["trials"] == 1
    # The engine's figures: tens of mm/s a revolution, about a metre per second a year.
    assert 0.0 < summary["mean_per_revolution_ms"] < 0.2
    assert summary["period_days"] == pytest.approx(6.56, abs=0.01)
    assert {"delta_v_per_year_ms", "propellant_kg", "held"} <= set(document["rows"][0])
    assert document["reference"]["frame"] == document["drift"]["frame"] == "rotating"
    assert document["sun"] is None and document["settings"]["sun_phase_deg"] is None
    # The drift runs past the revolutions the uncontrolled orbit lasts.
    lost = summary["uncontrolled_median_revolutions"]
    assert document["drift"]["days"] == pytest.approx(
        (lost + 2) * summary["period_days"], rel=0.01
    )
    json.dumps(document, allow_nan=False)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"orbit": "distant_retrograde"}, "offered on"),
        ({"trials": 0}, "1 to 50 trials"),
        ({"nav_position_km": -1.0}, "navigation error in position must not be negative"),
        ({"mass_kg": 0.0}, "mass and exhaust velocity must be positive"),
        ({"sun_phase_deg": float("nan")}, "Sun's angle must be a number"),
    ],
)
def test_station_keeping_is_refused_in_plain_words(settings: dict, message: str) -> None:
    orbit = settings.pop("orbit", "nrho_9_2_l2_southern")
    with pytest.raises(MissionError, match=message):
        keep_station(orbit, **settings)


def test_the_budget_document_carries_the_engines_rows_and_verdict() -> None:
    legs = [
        make_leg("Transfer and insertion", 400.0),
        make_leg("Disposal", 163.6, margin_pct=10.0, check="fail", note="came back"),
    ]
    document = budget_document(budget(legs, propellant_kg=250.0))
    assert document["schema"] == "orbitect.budget/1"
    assert document["legs"][1]["margin_pct"] == pytest.approx(10.0)
    assert document["rows"][1]["delta_v_ms"] == pytest.approx(179.96)
    assert document["rows"][0]["propellant_kg"] == pytest.approx(124.8267, abs=1e-4)
    assert document["summary"]["legs_failing"] == ["Disposal"]
    assert document["summary"]["check"] == "fail"
    assert document["vehicle"] == {
        "mass_kg": 1000.0,
        "exhaust_velocity_ms": 3000.0,
        "propellant_kg": 250.0,
    }


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: budget([]), "Add at least one leg"),
        (lambda: budget([make_leg("A", 1.0)], propellant_kg=5000.0), "less than the whole mass"),
        (lambda: make_leg("Arrive", -1.0), "delta-v must be a number, not negative"),
        (lambda: insertion_leg("nrho_9_2_l2_southern", 9.0), "between 0 and 3 km/s"),
        (lambda: insertion_leg("nowhere", 0.9), "no orbit named"),
    ],
)
def test_bad_legs_are_refused_in_plain_words(call, message: str) -> None:
    with pytest.raises(MissionError, match=message):
        call()


def test_the_arrival_leg_is_the_engines_patched_conic() -> None:
    # The engine's figure: 237.6 m/s at perilune, 1,193 km up, arriving at 0.9 km/s.
    leg = leg_document(insertion_leg("nrho_9_2_l2_southern", 0.9))
    assert leg["delta_v_ms"] == pytest.approx(237.6, abs=0.1)
    assert "1,193 km up" in leg["name"] and "0.9 km/s" in leg["source"]


def test_the_shipped_gateway_mission_matches_todays_documents(short_run) -> None:
    # Shipped because it takes minutes; same keys as documents built now, or
    # refresh with --refresh-precomputed.
    from orbitect.apps.web.demo import PRECOMPUTED_DIR

    keeping = json.loads((PRECOMPUTED_DIR / "keeping" / "nrho_9_2_l2_southern.json").read_text())
    fresh = keeping_document(short_run)
    assert set(keeping) == set(fresh) and set(keeping["summary"]) == set(fresh["summary"])
    assert keeping["summary"]["check"] == "pass" and keeping["summary"]["trials"] == 10
    plan = json.loads((PRECOMPUTED_DIR / "budget" / "gateway.json").read_text())
    built = budget_document(budget([make_leg("A", 1.0)]))
    assert plan["schema"] == built["schema"] and set(built) <= set(plan)
    assert set(plan["rows"][0]) == set(built["rows"][0])
    assert plan["keeping"] == keeping
    assert plan["summary"]["check"] == "pass"
    # The engine's figures: the arrival dominates, 237.6 m/s of about 239.
    assert plan["rows"][0]["delta_v_ms"] == pytest.approx(237.6, abs=0.1)
    assert plan["summary"]["delta_v_ms"] == pytest.approx(239.4, abs=1.0)


@pytest.mark.slow
def test_station_keeping_with_the_sun_carries_the_orbit_first() -> None:
    # About two minutes: the orbit carried 14 revolutions into the model with the
    # Sun at 30 degrees, then one trial of two. The engine's figures: the Sun
    # moves the orbit about 3,700 km and leaves a metre per second or so of v_x.
    document = keeping_document(keep_station(trials=1, revolutions=2, sun_phase_deg=30.0))
    carried = document["sun"]["carried"]
    assert carried["converged"] and 2_000.0 < carried["moved_km"] < 6_000.0
    assert 0.1 < carried["largest_vx_ms"] < 5.0
    assert document["sun"]["carried_path"]["frame"] == "rotating"
