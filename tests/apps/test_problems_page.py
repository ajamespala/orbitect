"""The problems page's adapter and document: one climb, four questions, each checked."""

import json
from itertools import pairwise

import pytest

from orbitect.apps.documents import PROBLEM_SCHEMA, problem_document
from orbitect.apps.missions import (
    CLIMB_POWERS,
    QUESTIONS,
    Climb,
    MissionError,
    climb_power_wkg,
    solve_climb,
)


@pytest.fixture(scope="module")
def budget() -> dict:
    return problem_document(solve_climb(Climb(question="budget")))


def test_the_solver_chooses_the_exhaust_velocity_and_a_limit_has_a_price(budget: dict) -> None:
    # The problems page's numbers: 15.8 km/s and 13.50% of the mass free; within
    # 80% of the free engine-on time, 14.0 km/s and 13.84%.
    free, limited = budget["answers"]
    assert free["label"] == "Free choice" and limited["label"] == "With the limit"
    assert free["exhaust_velocity_kms"] == pytest.approx(15.8, abs=0.1)
    assert free["propellant_fraction"] == pytest.approx(0.1350, abs=5e-4)
    assert limited["exhaust_velocity_kms"] == pytest.approx(14.0, abs=0.1)
    assert limited["propellant_fraction"] == pytest.approx(0.1384, abs=5e-4)
    assert limited["engine_on_hours"] == pytest.approx(0.8 * free["engine_on_hours"], rel=1e-4)
    assert limited["propellant_kg"] == pytest.approx(1000 * limited["propellant_fraction"])
    for item in (free, limited):
        assert item["passed"] and item["verdict"] == "It can be flown and is a local optimum"
        assert item["flight_hours"] == pytest.approx(0.467, abs=1e-3)
    # The limit is priced; the free answer's engine-on time is not limited at all.
    assert any(row["name"].startswith("Engine-on time") for row in limited["prices"])
    assert not any(row["name"].startswith("Engine-on time") for row in free["prices"])


def test_the_document_draws_the_climb_and_names_its_frame(budget: dict) -> None:
    assert budget["schema"] == PROBLEM_SCHEMA == "orbitect.problem/1"
    assert budget["frame"] == "inertial" and budget["center"] == "Earth"
    assert budget["question"]["label"] == QUESTIONS["budget"][0]
    assert budget["power_wkg"] == pytest.approx(climb_power_wkg(0.2))
    assert 15_000 < budget["power_wkg"] < 16_000
    piece = budget["answers"][0]["pieces"][0]
    radius = [(x * x + y * y) ** 0.5 for x, y in piece["position_km"]]
    assert radius[0] == pytest.approx(budget["r1_km"], abs=1.0)
    assert radius[-1] == pytest.approx(budget["r2_km"], abs=1.0)
    assert len(piece["t_hours"]) == len(piece["throttle"]) == len(radius)
    assert all(0.0 <= u <= 1.0 + 1e-6 for u in piece["throttle"])
    json.dumps(budget, allow_nan=False)


def test_whole_numbers_branch_where_the_free_answer_is_between_them() -> None:
    # At the lower power the free answer is 8.4 km/s, between the two engines on
    # offer. Branch and bound splits there: 7.9 km/s is kept, and 15.8 cannot climb.
    document = problem_document(solve_climb(Climb(question="whole", power=0.1)))
    free, whole = document["answers"]
    assert free["exhaust_velocity_kms"] == pytest.approx(8.37, abs=0.05)
    assert whole["exhaust_velocity_kms"] == pytest.approx(7.91, abs=0.01)
    assert whole["propellant_fraction"] > free["propellant_fraction"]
    assert [row["kept"] for row in document["whole"]] == ["split", "whole", "failed"]
    assert document["whole"][2]["propellant_fraction"] is None
    # What whole numbers cost, from whole.summary(): the extra share of the mass.
    rounding = document["rounding"]
    assert rounding["exhaust_velocity_kms"] == [pytest.approx(7.905, abs=0.01)]
    assert rounding["problems_solved"] == 3
    assert rounding["rounding_fraction"] == pytest.approx(
        whole["propellant_fraction"] - free["propellant_fraction"], abs=1e-6
    )


def test_three_phases_on_one_tank() -> None:
    # The problems page's answer: 23.4% of the mass, the coast at its shortest
    # and the electric engine running for most of the flight.
    document = problem_document(solve_climb(Climb(question="phases")))
    (staged,) = document["answers"]
    assert staged["propellant_fraction"] == pytest.approx(0.234, abs=1e-3)
    assert staged["exhaust_velocity_kms"] is None and staged["passed"]
    assert [piece["name"] for piece in staged["pieces"]] == [
        "Chemical burn",
        "Coast",
        "Electric burn",
    ]
    hours = {phase["name"]: phase["hours"] for phase in document["phases"]}
    # Each phase checked on its own, from each report's summary.
    assert all(phase["flyable"] and phase["optimal"] for phase in document["phases"])
    assert hours["Electric burn"] == pytest.approx(0.44, abs=0.01)
    assert hours["Coast"] < hours["Chemical burn"] < hours["Electric burn"]
    # The pieces follow one another on the time axis.
    pieces = staged["pieces"]
    for before, after in pairwise(pieces):
        assert after["t_hours"][0] == pytest.approx(before["t_hours"][-1], abs=1e-4)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"question": "everything"}, "no question named"),
        ({"power": 5.0}, "power must be between"),
        ({"budget_share": 0.1}, "limit must be between"),
        ({"mass_kg": -1.0}, "mass must be positive"),
    ],
)
def test_a_question_out_of_range_is_refused_in_plain_words(settings: dict, message: str) -> None:
    with pytest.raises(MissionError, match=message):
        Climb(**settings)


def test_the_powers_on_offer_are_in_range() -> None:
    assert [value for _, value in CLIMB_POWERS.values()] == [0.1, 0.2, 0.35]


@pytest.mark.slow
def test_sizing_the_escapes_engine_confirms_its_choice() -> None:
    # The problems page's numbers: 3,193 m/s and 102.35 kg, confirmed either side.
    from orbitect.apps.documents import sizing_document
    from orbitect.apps.missions import size_escape_engine

    document = sizing_document(size_escape_engine())
    summary = document["summary"]
    assert summary["passed"] and summary["chosen_ms"] == pytest.approx(3193.0, abs=10.0)
    assert summary["propellant_kg"] == pytest.approx(102.35, abs=0.05)
    assert [s["role"] for s in document["solves"]] == [
        "level",
        "level",
        "level",
        "free",
        "below",
        "above",
    ]
    json.dumps(document, allow_nan=False)


def test_sizing_refuses_levels_out_of_range() -> None:
    from orbitect.apps.missions import size_escape_engine

    with pytest.raises(MissionError, match="between 2,000 and 6,000 m/s"):
        size_escape_engine([1000.0, 3000.0])
