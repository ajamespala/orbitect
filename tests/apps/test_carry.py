"""An orbit carried into a model with the Sun, as the viewer shows it."""

from __future__ import annotations

import json

import pytest

from orbitect.apps.documents import carried_document
from orbitect.apps.missions import MissionError, carry_orbit
from orbitect.orbits.catalog import load_orbit


def test_the_gateway_orbit_carried_with_the_sun_stays_continuous() -> None:
    # Two revolutions, a few seconds. The engine's figures for six: the Sun moves
    # the 9:2 orbit some 2,000 km and the arcs join to micrometres.
    orbit = load_orbit("nrho_9_2_l2_southern")
    document = carried_document(carry_orbit(list(orbit.x0), orbit.period_days, revolutions=2))
    assert document["schema"] == "orbitect.carried/1" and document["label"] == "With the Sun"
    summary = document["summary"]
    assert summary["passed"] and summary["defect_km"] < 1e-6
    assert 100.0 < summary["moved_km"] < 10_000.0
    assert document["original"]["frame"] == document["carried"]["frame"] == "rotating"
    json.dumps(document, allow_nan=False)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"model": "moon"}, "no model named"),
        ({"revolutions": 0}, "1 to 40 revolutions"),
        ({"departure_utc": "soon"}, "not a date"),
    ],
)
def test_carrying_is_refused_in_plain_words(settings: dict, message: str) -> None:
    orbit = load_orbit("nrho_9_2_l2_southern")
    with pytest.raises(MissionError, match=message):
        carry_orbit(list(orbit.x0), orbit.period_days, **settings)
