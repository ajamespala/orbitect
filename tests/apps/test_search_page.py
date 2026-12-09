"""The low-energy baseline and the route search, as the viewer shows them."""

from __future__ import annotations

from typing import ClassVar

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


class _Search:
    """A route search's result, as plain as search_document needs it."""

    budget: ClassVar[dict] = {"starts": 3, "hops": 1, "solve_seconds": 150.0}
    basins: tuple = ()
    baseline = None

    def rows(self) -> list[dict]:
        timed = "Maximum_WallTime_Exceeded"
        return [
            {"run": 0, "kind": "local answer", "status": "Solve_Succeeded"},
            {"run": 1, "kind": "start", "status": timed},
            {"run": 2, "kind": "start", "status": "Solve_Succeeded"},
            {"run": 3, "kind": "start", "status": timed},
            {"run": 4, "kind": "hop", "status": timed},
        ]

    def basin_rows(self) -> list[dict]:
        return []

    def summary(self) -> dict:
        return {"solves": 5, "budget": self.budget}


def test_the_search_says_how_many_starts_ran_out_of_time() -> None:
    from orbitect.apps.documents import search_document

    effort = search_document(_Search())["effort"]
    assert effort == {
        "starts": 3,
        "timed_out_starts": 2,
        "timed_out_solves": 3,
        "solve_seconds": 150.0,
    }


@pytest.mark.parametrize(("longer", "seconds"), [(False, 150.0), (True, 300.0)])
def test_a_longer_search_gives_each_solve_twice_the_time(
    longer: bool, seconds: float, monkeypatch: pytest.MonkeyPatch, result: MissionResult
) -> None:
    import orbitect.apps.missions as missions
    import orbitect.optimize.search as search

    asked: dict = {}
    monkeypatch.setattr(missions, "fly", lambda *args, **kwargs: result)
    monkeypatch.setattr(search, "global_search", lambda problem, **kwargs: asked.update(kwargs))
    search_routes(Mission(), longer=longer)
    assert asked["solve_seconds"] == seconds
