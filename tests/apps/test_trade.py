"""The trade for one trip: every kind of answer, with the keep-out zone and without."""

import json
import math
from itertools import pairwise

import pytest

import orbitect.apps.missions as missions
from orbitect.apps.documents import TRADE_SCHEMA, trade_document, trade_request_document
from orbitect.apps.missions import (
    ROUTE_KINDS,
    Mission,
    MissionError,
    Progress,
    RoutePoint,
    RouteSeries,
    RouteTrade,
    SunFlight,
    Vehicle,
    check_flight_days,
    check_shooting_growth,
    compare_routes,
)
from orbitect.models.thrust import propellant_mass


def by(trade: RouteTrade, kind: str, zone: bool) -> RouteSeries:
    (found,) = [s for s in trade.series if s.kind == kind and s.zone == zone]
    return found


@pytest.fixture(scope="module")
def direct_updates() -> list[Progress]:
    return []


@pytest.fixture(scope="module")
def direct(direct_updates: list[Progress]) -> RouteTrade:
    """The reference escape's direct exits, thrusting, with the zone and without."""
    return compare_routes(kinds=["direct"], progress=direct_updates.append)


def test_direct_exits_reproduce_the_known_answers(
    direct: RouteTrade, direct_updates: list[Progress]
) -> None:
    assert direct.kinds == ("direct",) and [s.zone for s in direct.series] == [True, False]
    (with_zone,) = by(direct, "direct", True).points
    (without,) = by(direct, "direct", False).points
    # The escape page: 264.6 m/s in 42.5 days with the sphere, 227.8 in 57.6 without.
    assert with_zone.delta_v_ms == pytest.approx(264.6, abs=0.2)
    assert with_zone.flight_days == pytest.approx(42.5, abs=0.2)
    assert without.delta_v_ms == pytest.approx(227.8, abs=0.3)
    assert without.flight_days == pytest.approx(57.6, abs=0.3)
    for point in (with_zone, without):
        assert (
            point.passed and point.verdict == "The trajectory can be flown and is a local optimum"
        )
        # Thrusters on each axis: the propellant follows the per-axis effort,
        # which is more than the path's delta-v.
        assert point.propellant_kg > propellant_mass(point.delta_v_ms, 1000.0, 3000.0)
        assert point.detail == "Thrusting at up to 1 N on each axis, then coasting"
        assert point.limit_days is None
    # The zone's price among direct exits, and the cheapest of each column.
    assert direct.cheapest(True) is with_zone and direct.cheapest(False) is without
    # Each stage is said once as it begins, then again after each mesh refinement,
    # so that a job can be stopped between refinements.
    first = {update.message: update.fraction for update in reversed(direct_updates)}
    assert list(dict.fromkeys(update.message for update in direct_updates)) == [
        "Direct exit with the keep-out zone",
        "Direct exit without the keep-out zone",
        "Done",
    ]
    assert list(first.values())[::-1] == [0.0, 0.5, 1.0]
    fractions = [update.fraction for update in direct_updates]
    assert fractions == sorted(fractions)


def test_the_instant_burn_is_the_floor_for_leaving_at_once(direct: RouteTrade) -> None:
    trade = compare_routes(kinds=["instant"], zones=[True])
    (series,) = trade.series
    (floor,) = series.points
    # The escape page: one kick of 163.6 m/s at departure, away in 37.4 days.
    assert floor.delta_v_ms == pytest.approx(163.6, abs=0.2)
    assert floor.flight_days == pytest.approx(37.4, abs=0.3)
    assert floor.passed and floor.detail.startswith("One burn: 163.6 m/s on day 0.0")
    assert floor.delta_v_ms < by(direct, "direct", True).points[0].delta_v_ms
    assert series.label == "Direct, one instant burn" and series.zone is True


def test_aimed_burns_need_the_zone_gone_and_fall_with_the_time_allowed() -> None:
    trade = compare_routes(kinds=["aimed"], flight_days=[100.0, 120.0, 150.0])
    shut, free = by(trade, "aimed", True), by(trade, "aimed", False)
    # With the sphere every trajectory that leaves the halo enters it.
    assert shut.points == () and shut.note.startswith("0 of 60 trajectories")
    assert "no burn to aim" in shut.note
    # Without it: 0.095 m/s within 100 days, 0.014 within 120, 0.0007 within 150.
    assert [point.limit_days for point in free.points] == [100.0, 120.0, 150.0]
    assert [point.delta_v_ms for point in free.points] == pytest.approx(
        [0.0948, 0.0136, 0.00068], rel=0.03
    )
    for point in free.points:
        assert point.passed and point.flight_days <= point.limit_days + 1e-9
        assert point.verdict == "Flown through the propagator: it arrives. Not optimized"
        assert "then a coast" in point.detail
    # 32 g, 4.5 g and 0.2 g of a 1,000 kg vehicle.
    assert [1000 * point.propellant_kg for point in free.points] == pytest.approx(
        [31.6, 4.5, 0.23], rel=0.05
    )
    assert free.note.startswith("15 of 60 trajectories that leave the orbit arrive")
    assert trade.cheapest(True) is None and trade.cheapest(False) is free.points[-1]
    # Each burn flown again with the Sun on 1 Jan 2027: it arrives, but so does
    # the halo with no burn at all, after 71 days. The Sun moves a vehicle on the
    # halo far more than a millimetre-per-second burn does, so the page says the
    # Sun, not the burn, decides the route.
    for point in free.points:
        sun = point.with_sun
        assert sun is not None and sun.passed
        assert 60.0 < sun.flight_days <= point.limit_days
        assert "so does the orbit with no burn at all, in 71" in sun.verdict
        assert sun.verdict.endswith("the Sun, not the burn, decides this route")


def test_scanned_burns_are_shrunk_for_each_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    # A small grid, so the scan and the shrinking take seconds: two sizes at
    # four points round the orbit, and a few trials for each limit.
    monkeypatch.setattr(missions, "_SCAN_MS", (5.0, 20.0))
    monkeypatch.setattr(missions, "_SCAN_WAITS", 4)
    monkeypatch.setattr(missions, "_SHRINK_TRIALS", 4)
    seen: list[Progress] = []
    trade = compare_routes(kinds=["scanned"], flight_days=[60.0, 100.0], progress=seen.append)
    shut, free = by(trade, "scanned", True), by(trade, "scanned", False)
    assert shut.points == ()
    assert shut.note == "None of the 16 burns tried arrives: 16 ended as 'Lunar keepout'."
    assert free.points and "of 16 burns tried arrive" in free.note
    sizes = [point.delta_v_ms for point in free.points]
    # A longer limit never needs a larger burn, and shrinking never grows one.
    assert sizes == sorted(sizes, reverse=True) and sizes[0] <= 20.0
    assert all(point.passed and point.limit_days in (60.0, 100.0) for point in free.points)
    assert any("flown" in update.message for update in seen)
    fractions = [update.fraction for update in seen if update.message != "Done"]
    assert fractions == sorted(fractions) and fractions[0] >= 0.0 and fractions[-1] < 1.0


def test_a_trade_out_of_time_says_what_it_did_not_reach() -> None:
    trade = compare_routes(time_limit_s=0.0)
    assert trade.kinds == ROUTE_KINDS and len(trade.series) == 10
    for series in trade.series:
        assert series.points == ()
        assert series.note == "Not looked for: the time allowed ran out first."
    assert trade.cheapest(True) is None and trade.cheapest(False) is None


def test_what_cannot_be_compared_is_refused_in_plain_words() -> None:
    with pytest.raises(MissionError, match="between 2 and 365 days"):
        compare_routes(flight_days=[1000.0])
    with pytest.raises(MissionError, match="between 2 and 365 days"):
        check_flight_days([])
    with pytest.raises(MissionError, match="one or more of"):
        compare_routes(kinds=["teleport"])
    with pytest.raises(MissionError, match="one or more of"):
        compare_routes(zones=[])
    assert check_flight_days([150, 60.0]) == (60.0, 150.0)
    for growth in (1.0, 1e9, math.nan):
        with pytest.raises(MissionError, match="growth over one shooting arc"):
            compare_routes(shooting_growth=growth)
    assert check_shooting_growth(100.0) == 100.0


# --- The document --------------------------------------------------------------------------


def made_up_trade() -> RouteTrade:
    """A trade with one answer of each sort, for the document and the web layer."""
    passed = RoutePoint(42.5, 264.6, 84.4, True, "It can be flown", "Thrusting, then coasting")
    aimed = RoutePoint(
        117.7,
        0.0136,
        0.0045,
        True,
        "It arrives",
        "One burn, then a coast",
        120.0,
        with_sun=SunFlight(True, 79.0, "With the Sun it arrives, in 79.0 days"),
    )
    failed = RoutePoint(149.8, 0.0007, 0.0002, False, "It does not arrive", "One burn", 150.0)
    mission = Mission(vehicle=Vehicle(mass_kg=1000.0), max_days=90.0)
    return RouteTrade(
        mission,
        (120.0, 150.0),
        (
            RouteSeries("direct", True, "Direct, thrusting", "Leave at once.", (passed,), "", 7.0),
            RouteSeries(
                "direct", False, "Direct, thrusting", "Leave at once.", (), "No answer.", 2.0
            ),
            RouteSeries(
                "aimed", True, "A small burn, aimed", "Aimed.", (), "0 of 60 arrive.", 1.0
            ),
            RouteSeries(
                "aimed", False, "A small burn, aimed", "Aimed.", (aimed, failed), "", 11.0
            ),
        ),
    )


def test_trade_document_carries_every_series_with_units() -> None:
    trade = made_up_trade()
    document = json.loads(json.dumps(trade_document(trade), allow_nan=False))
    assert document["schema"] == TRADE_SCHEMA
    asked = trade_request_document(trade.mission, (120.0, 150.0), ("direct", "aimed"))
    assert document["request"] == asked
    assert asked["flight_days"] == [120.0, 150.0] and asked["kinds"] == ["direct", "aimed"]
    assert asked["shooting_growth"] == 1000.0
    assert asked["options"]["max_days"] == 90.0 and asked["start"] == "halo_l2_southern"
    assert document["start"]["label"] == "L2 halo orbit"
    assert document["destination"] == {
        "id": "leave_earth_moon",
        "label": "Leave the Earth-Moon system",
    }
    assert document["zone"] == {"label": "Keep-out zone", "radius_km": 62112.0}
    assert [(s["kind"], s["zone"]) for s in document["series"]] == [
        ("direct", True),
        ("direct", False),
        ("aimed", True),
        ("aimed", False),
    ]
    direct, empty, _, aimed = document["series"]
    assert direct["label"] == "Direct, thrusting" and direct["elapsed_s"] == 7.0
    assert direct["points"] == [
        {
            "flight_days": 42.5,
            "delta_v_ms": 264.6,
            "propellant_kg": 84.4,
            "passed": True,
            "verdict": "It can be flown",
            "detail": "Thrusting, then coasting",
            "limit_days": None,
            "arc_starts_days": None,
            "with_sun": None,
        }
    ]
    assert empty["points"] == [] and empty["note"] == "No answer."
    assert [point["limit_days"] for point in aimed["points"]] == [120.0, 150.0]
    assert aimed["points"][0]["with_sun"] == {
        "passed": True,
        "flight_days": 79.0,
        "verdict": "With the Sun it arrives, in 79.0 days",
    }
    assert aimed["points"][1]["with_sun"] is None
    for series in document["series"]:
        for point in series["points"]:
            for key in point:
                assert key.endswith(("_days", "_ms", "_kg")) or key in {
                    "passed",
                    "verdict",
                    "detail",
                    "with_sun",
                }, key
            if point["with_sun"] is not None:
                assert set(point["with_sun"]) == {"passed", "flight_days", "verdict"}
    # The cheapest answer that passed: the failed 0.0007 m/s does not count.
    cheapest = document["cheapest"]
    assert cheapest["with_zone"]["kind"] == "direct"
    assert cheapest["with_zone"]["delta_v_ms"] == 264.6
    assert cheapest["without_zone"]["kind"] == "aimed"
    assert cheapest["without_zone"]["delta_v_ms"] == 0.0136


def test_multiple_shooting_needs_a_scanned_burn_to_start_from() -> None:
    trade = compare_routes(kinds=["shooting"], flight_days=[60.0])
    for zone in (True, False):
        series = by(trade, "shooting", zone)
        assert series.points == ()
        assert "Needs a scanned burn to start from" in series.note


def test_multiple_shooting_optimizes_the_scanned_burn_to_a_local_optimum() -> None:
    # The 60-day scanned burn of 5.0 m/s becomes 3.23 m/s for the same 55.8 days
    # (the guide's multiple-shooting example), checked by its own measure.
    trade = compare_routes(kinds=["scanned", "shooting"], zones=[False], flight_days=[60.0])
    (scanned,) = by(trade, "scanned", False).points
    (optimized,) = by(trade, "shooting", False).points
    assert optimized.delta_v_ms == pytest.approx(3.23, abs=0.02)
    assert optimized.delta_v_ms < scanned.delta_v_ms
    assert optimized.flight_days == pytest.approx(55.8, abs=0.3)
    assert optimized.passed and optimized.verdict.endswith("is a local optimum")
    assert "first-order measure" in optimized.detail
    assert optimized.limit_days == 60.0
    # Where shooting_mesh cut the flight: from departure on, inside the flight.
    starts = optimized.arc_starts_days
    assert starts is not None and starts[0] == 0.0
    assert all(a < b for a, b in pairwise(starts)) and starts[-1] < optimized.flight_days
    assert f"on {len(starts)} arcs" in optimized.detail
    # A finer cut, allowing a hundredfold growth over each arc, has more arcs.
    finer = compare_routes(
        kinds=["scanned", "shooting"], zones=[False], flight_days=[60.0], shooting_growth=100.0
    )
    (fine,) = by(finer, "shooting", False).points
    assert fine.arc_starts_days is not None and len(fine.arc_starts_days) > len(starts)
    assert fine.delta_v_ms == pytest.approx(optimized.delta_v_ms, abs=0.05)
    assert trade_document(finer)["request"]["shooting_growth"] == 100.0
