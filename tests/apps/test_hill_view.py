"""The Hill region for the viewer, its document, and each orbit's own periodicity check."""

import json

import numpy as np
import pytest

from orbitect.apps.documents import HILL_SCHEMA, family_document, hill_document
from orbitect.apps.hill import GATEWAY_LABELS, hill_region, regime_jacobis
from orbitect.apps.missions import CLOSURE_LIMIT_KM, FamilyRibbon, MissionError
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.hill import gateways, speed

MODEL = CR3BP(EARTH_MOON.mu)


def test_at_a_halos_energy_l1_and_l2_are_open_and_l3_is_shut() -> None:
    region = hill_region(3.0512)  # the catalog's southern L2 halo
    assert region.open == {"L1": True, "L2": True, "L3": False, "L4": False, "L5": False}
    assert region.labels == [
        GATEWAY_LABELS["L1"][0],
        GATEWAY_LABELS["L2"][0],
        GATEWAY_LABELS["L3"][1],
        GATEWAY_LABELS["L4"][1],
    ]


def test_each_regime_value_has_its_own_shape() -> None:
    values = regime_jacobis()
    assert list(values) == ["closed", "L1", "L2", "L3", "L4"]
    opened = [sum(hill_region(c, samples=9).open.values()) for c in values.values()]
    assert opened == [0, 1, 2, 3, 5]
    # Each value lies strictly between two gateways, never on one.
    gates = set(gateways(MODEL).values())
    assert all(min(abs(c - g) for g in gates) > 1e-3 for c in values.values())


def test_the_surface_is_where_the_speed_is_zero() -> None:
    document = hill_document(hill_region(3.1))
    km = np.array(document["surface"]["vertices_km"], dtype=float)
    vertices = np.asarray(units.length_to_nd(km, EARTH_MOON))
    # Rounded to the km, a vertex is within a km of the surface, so the speed
    # there is at most a few m/s; anywhere else it would be hundreds.
    v = np.nan_to_num(speed(MODEL, vertices, 3.1))
    assert float(units.velocity_to_kms(v.max(), EARTH_MOON)) < 0.01
    triangles = np.array(document["surface"]["triangles"])
    assert triangles.shape[1] == 3 and triangles.max() < len(km)
    assert len(triangles) > 1000


def test_the_outline_lies_in_the_plane_of_the_moons_orbit() -> None:
    document = hill_document(hill_region(3.1))
    assert document["curves_km"]
    for curve in document["curves_km"]:
        assert len(curve) > 10
        assert all(point[2] == 0 for point in curve)


def test_below_every_gateway_nothing_in_the_plane_is_forbidden() -> None:
    region = hill_region(2.9)
    assert all(region.open.values())
    assert region.labels[-1] == GATEWAY_LABELS["L4"][0]
    assert region.curves == []


def test_the_document_is_strict_json_named_and_framed() -> None:
    document = hill_document(hill_region(3.1), exact=False)
    assert document["schema"] == HILL_SCHEMA
    assert document["frame"] == "rotating"
    assert document["exact"] is False
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    values = list(document["gateways_nd"].values())
    assert values == sorted(values, reverse=True)


@pytest.mark.parametrize(
    ("jacobi", "samples"), [(float("nan"), 25), (float("inf"), 25), (3.1, 5), (3.1, 99)]
)
def test_requests_out_of_range_are_refused(jacobi: float, samples: int) -> None:
    with pytest.raises(MissionError) as caught:
        hill_region(jacobi, samples=samples)
    assert caught.value.code == "invalid_value"


def test_every_catalog_orbit_comes_back_to_its_start(ribbon: FamilyRibbon) -> None:
    document = family_document(ribbon)
    assert document["closure_limit_km"] == CLOSURE_LIMIT_KM
    for member in document["members"]:
        assert 0.0 <= member["closure_km"] < CLOSURE_LIMIT_KM
