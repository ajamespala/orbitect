"""The low-energy baseline and the route search, as the viewer shows them."""

from __future__ import annotations

import pytest

from orbitect.apps.documents import baseline_document, solve_document
from orbitect.apps.missions import Mission, MissionError, MissionResult, search_routes


def test_the_default_answer_has_its_low_energy_baseline_beside_it(result: MissionResult) -> None:
    # The engine's own finding: with the keep-out zone no single burn of 0.5 to
    # 50 m/s reaches the goal by coasting within 120 days (112 tried).
    baseline = solve_document(result)["baseline"]
    assert baseline is not None and baseline["found"] is False
    assert baseline["burns_tried"] == 112 and "No single burn" in baseline["label"]
    assert baseline_document(None) is None


@pytest.mark.parametrize("settings", [{"model": "sun"}, {"engine": "electric"}])
def test_a_route_search_is_refused_where_it_does_not_apply(settings: dict) -> None:
    with pytest.raises(MissionError, match="route search"):
        search_routes(Mission(**settings))
