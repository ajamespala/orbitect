"""Learned warm starts as the viewer poses and shows them."""

from __future__ import annotations

import json

import pytest

from orbitect.apps.documents import learned_document, start_comparison_document
from orbitect.apps.missions import (
    LEARN_EXTRA,
    LearnedFind,
    MissionError,
    escape_family,
    find_from_learned,
)


@pytest.mark.parametrize(
    ("thrust", "keepout", "message"),
    [(0.5, 60000.0, "thrust of 0.9 to 1.5"), (1.2, 70000.0, "54,000 to 64,000 km")],
)
def test_learned_starts_are_refused_outside_the_examples(
    thrust: float, keepout: float, message: str
) -> None:
    with pytest.raises(MissionError, match=message):
        find_from_learned(thrust, keepout, "unused.npz")


def test_the_family_is_the_escape_with_thrust_and_keepout_varied() -> None:
    family = escape_family()
    assert family.size == 2
    assert family.build([1.2, 60000.0]) is not None


def test_a_learned_find_says_what_each_start_did() -> None:
    found = LearnedFind(
        1.2,
        60000.0,
        None,
        [
            {
                "start": "nearest",
                "converged": True,
                "flies": False,
                "optimal": None,
                "cost": float("nan"),
                "time_s": 9.0,
                "status": "Solve_Succeeded",
            },
        ],
        False,
    )
    document = learned_document(found)
    assert document["schema"] == "orbitect.learned/1" and document["best"] is None
    assert document["request"] == {"thrust_mms2": 1.2, "keepout_km": 60000.0}
    assert LEARN_EXTRA in document["network_note"]
    assert document["candidates"][0]["cost"] is None
    json.dumps(document, allow_nan=False)
    comparison = start_comparison_document(
        {"problems": 12, "rows": [], "time_saved_against_cold": {}}
    )
    assert comparison["schema"] == "orbitect.start-comparison/1"
