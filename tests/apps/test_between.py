"""Orbits of a computed family between the members its walk found: family.member and family.at."""

import json

import pytest

from orbitect.apps.documents import MEMBER_SCHEMA, member_document, member_request_document
from orbitect.apps.missions import CLOSURE_LIMIT_KM, FamilyRibbon, MissionError, family_orbits


def test_the_orbit_at_any_place_along_the_family(computed_halos: FamilyRibbon) -> None:
    members = computed_halos.members
    middle = 0.5 * (members[10].arclength + members[11].arclength)
    (orbit,) = family_orbits("halo-l2-s", arclength_nd=middle)
    assert orbit.arclength == pytest.approx(middle)
    # Between its neighbors in period, and a true periodic orbit of the model.
    low, high = sorted((members[10].orbit.period_days, members[11].orbit.period_days))
    assert low <= orbit.orbit.period_days <= high
    assert orbit.closure_km < CLOSURE_LIMIT_KM


def test_every_orbit_with_a_given_period(computed_halos: FamilyRibbon) -> None:
    orbits = family_orbits("halo-l2-s", period_days=7.0)
    assert orbits
    for orbit in orbits:
        assert orbit.orbit.period_days == pytest.approx(7.0, abs=1e-6)
        assert orbit.closure_km < CLOSURE_LIMIT_KM
        assert 0.0 <= orbit.arclength <= computed_halos.members[-1].arclength


@pytest.mark.parametrize(
    ("asked", "code"),
    [
        ({"family_id": "vertical-l1", "arclength_nd": 0.1}, "not_computable"),
        ({"family_id": "halo-l2-s"}, "invalid_value"),
        ({"family_id": "halo-l2-s", "arclength_nd": 0.1, "period_days": 7.0}, "invalid_value"),
        ({"family_id": "halo-l2-s", "arclength_nd": 1e6}, "invalid_value"),
        ({"family_id": "halo-l2-s", "period_days": 1000.0}, "no_orbit"),
    ],
)
def test_requests_that_cannot_be_answered_say_why(
    computed_halos: FamilyRibbon, asked: dict, code: str
) -> None:
    family = asked.pop("family_id")
    with pytest.raises(MissionError) as caught:
        family_orbits(family, **asked)
    assert caught.value.code == code


def test_the_document_carries_orbits_like_a_familys_members(computed_halos: FamilyRibbon) -> None:
    request = member_request_document("halo-l2-s", (), 60, period_days=7.0)
    document = member_document(family_orbits("halo-l2-s", period_days=7.0), request)
    assert document["schema"] == MEMBER_SCHEMA and document["frame"] == "rotating"
    assert document["request"]["family"]["source"] == "computed"
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    for orbit in document["orbits"]:
        assert orbit["index"] is None
        assert {"arclength_nd", "period_days", "closure_km", "position_km"} <= set(orbit)
