"""The web API: endpoints, error shapes and one real solve end to end."""

import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from lyapunov import lyapunov

from orbitect import __version__
from orbitect.apps.documents import (
    FAMILIES_SCHEMA,
    FAMILY_SCHEMA,
    HILL_SCHEMA,
    OPTIONS_SCHEMA,
    ORBIT_SCHEMA,
    SOLVE_SCHEMA,
    TRANSFERS_SCHEMA,
    families_document,
    mission_document,
    options_document,
)
from orbitect.apps.missions import Mission
from orbitect.apps.web.server import STATIC_DIR, create_app

from stub_solver import StubBrowser, StubSolver


def wait_for(client: TestClient, job_id: str, timeout: float = 120.0, at: str = "solves") -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/{at}/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"solve still {job['status']} after {timeout} s")


@pytest.fixture
def client(stub: StubSolver, stub_browser: StubBrowser, flier, comparer) -> Iterator[TestClient]:
    stand_ins = {"solver": stub, "browser": stub_browser, "flier": flier, "comparer": comparer}
    with TestClient(create_app(**stand_ins)) as client:
        yield client
    stub.gate.set()


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_options(client: TestClient) -> None:
    response = client.get("/api/options")
    assert response.status_code == 200
    assert response.json() == options_document()
    assert response.json()["schema"] == OPTIONS_SCHEMA


def test_orbit(client: TestClient) -> None:
    response = client.get("/api/orbits/distant_retrograde")
    assert response.status_code == 200
    document = response.json()
    assert document["schema"] == ORBIT_SCHEMA and document["id"] == "distant_retrograde"
    assert len(document["position_km"]) == 361


def test_unknown_orbit_is_a_404_in_plain_words(client: TestClient) -> None:
    response = client.get("/api/orbits/no_such_orbit")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "unknown_orbit", "message": "There is no orbit named 'no_such_orbit'."}
    }


def test_solve_is_queued_then_done(client: TestClient, stub: StubSolver) -> None:
    stub.gate.clear()
    response = client.post("/api/solves", json={"start": "distant_retrograde"})
    assert response.status_code == 202
    queued = response.json()
    assert queued["status"] in ("queued", "running") and queued["result"] is None
    # Whatever the body leaves out takes its default.
    assert queued["request"] == mission_document(Mission(start="distant_retrograde"))
    assert stub.started.wait(timeout=10.0)
    running = client.get(f"/api/solves/{queued['id']}").json()
    assert running["status"] == "running"
    assert running["progress"]["message"] == "Optimizing the departure: 265.2 m/s"
    stub.gate.set()
    done = wait_for(client, queued["id"])
    assert done["status"] == "done" and done["error"] is None
    assert done["result"]["schema"] == SOLVE_SCHEMA
    assert done["result"]["request"]["start"] == "distant_retrograde"


def test_empty_body_is_the_default_mission(client: TestClient, stub: StubSolver) -> None:
    job = client.post("/api/solves", json={}).json()
    assert job["request"] == mission_document(Mission())
    wait_for(client, job["id"])
    # The same request again is answered from the finished job.
    again = client.post("/api/solves", json=mission_document(Mission())).json()
    assert again["id"] == job["id"] and again["status"] == "done"
    assert len(stub.calls) == 1


def test_full_request_reaches_the_solver(client: TestClient, stub: StubSolver) -> None:
    body = {
        "start": "nrho_9_2_l2_southern",
        "destination": "leave_and_stay_out",
        "vehicle": {
            "mass_kg": 500.0,
            "thrust_n": 2.0,
            "exhaust_velocity_ms": 2200.0,
            "propellant_on_board_kg": 80.0,
            "power_w": 4500.0,
            "efficiency": 0.7,
            "isp_min_s": 1200.0,
            "isp_max_s": 2500.0,
        },
        "options": {
            "keepout_km": 40000.0,
            "max_days": 90.0,
            "free_departure": True,
            "engine": "single",
            "track_mass": True,
            "minimize": "propellant",
            "cross_check": True,
            "model": "sun",
            "departure_utc": "2027-03-01T06:30:00",
            "real_system": False,
            "hold_band": False,
            "moon_field_degree": 0,
            "on_off": False,
            "robust": False,
            "robust_thrust_pct": 1.0,
            "robust_pointing_deg": 0.5,
            "robust_delay_hours": 1.0,
            "robust_outage_hours": 0.0,
        },
    }
    job = client.post("/api/solves", json=body).json()
    assert job["request"] == body
    wait_for(client, job["id"])
    assert mission_document(stub.calls[0]) == body


@pytest.mark.parametrize(
    ("body", "code", "words"),
    [
        ({"start": "atlantis"}, "unknown_start", "no start orbit named 'atlantis'"),
        ({"destination": "mars"}, "unknown_destination", "no destination named 'mars'"),
        ({"vehicle": {"thrust_n": 0}}, "invalid_value", "Thrust must be a positive number"),
        ({"vehicle": {"efficiency": 1.5}}, "invalid_value", "reaches the jet"),
        ({"options": {"departure_utc": "soon"}}, "invalid_value", "is not a date"),
        ({"options": {"model": "warp"}}, "invalid_request", "options.model"),
        (
            {"vehicle": {"isp_min_s": 3000, "isp_max_s": 2000}},
            "invalid_value",
            "at least the lowest",
        ),
        (
            {"vehicle": {"power_w": -1}},
            "invalid_value",
            "Electrical power must be a positive number",
        ),
        ({"options": {"max_days": 9999}}, "invalid_value", "between 2 and 365 days"),
        ({"start": "low_prograde_eastern"}, "start_in_keepout", "inside the 62,112 km"),
        ({"options": {"max_days": "soon"}}, "invalid_request", "options.max_days"),
        ({"options": {"free_departure": "maybe"}}, "invalid_request", "options.free_departure"),
        ({"vehicle": {"colour": "red"}}, "invalid_request", "vehicle.colour"),
        ({"options": {"engine": "warp"}}, "invalid_request", "options.engine"),
        (
            {"options": {"engine": "instant", "minimize": "time"}},
            "invalid_value",
            "Only thrusters can minimize",
        ),
        ({"vehicle": {"propellant_on_board_kg": 5000}}, "invalid_value", "less than the"),
        ({"strat": "halo_l2_southern"}, "invalid_request", "strat"),
    ],
)
def test_bad_requests_are_422_with_a_reason(
    client: TestClient, stub: StubSolver, body: dict, code: str, words: str
) -> None:
    response = client.post("/api/solves", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == code and words in error["message"]
    assert stub.calls == []


def test_failed_solve_carries_its_reason(client: TestClient) -> None:
    job = client.post("/api/solves", json={"options": {"max_days": 13}}).json()
    failed = wait_for(client, job["id"])
    assert failed["status"] == "failed" and failed["result"] is None
    assert failed["error"]["code"] == "no_trajectory"


def test_unknown_solve_is_a_404(client: TestClient) -> None:
    response = client.get("/api/solves/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_solve"


def test_too_many_waiting_solves_is_a_429(client: TestClient, stub: StubSolver) -> None:
    stub.gate.clear()
    for days in range(20, 28):
        assert client.post("/api/solves", json={"options": {"max_days": days}}).status_code == 202
    response = client.post("/api/solves", json={"options": {"max_days": 99}})
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "busy"


def test_families_are_listed(client: TestClient) -> None:
    response = client.get("/api/families")
    assert response.status_code == 200
    assert response.json() == families_document()
    assert response.json()["schema"] == FAMILIES_SCHEMA


def test_family_is_a_job_that_ends_in_a_family_document(
    client: TestClient, stub_browser: StubBrowser
) -> None:
    response = client.post("/api/jobs", json={"kind": "family", "request": {"id": "dro"}})
    assert response.status_code == 202
    queued = response.json()
    assert queued["kind"] == "family"
    assert queued["request"] == {"id": "dro", "source": "catalog"}
    done = wait_for(client, queued["id"], at="jobs")
    assert done["status"] == "done" and done["error"] is None
    assert done["result"]["schema"] == FAMILY_SCHEMA and len(done["result"]["members"]) == 8
    assert done["progress"]["fraction"] == 0.25
    # Asked again, the family comes from the finished job.
    again = client.post("/api/jobs", json={"kind": "family", "request": {"id": "dro"}}).json()
    assert again["id"] == queued["id"] and again["status"] == "done"
    assert stub_browser.calls == ["dro"]


def test_family_request_defaults_to_the_opening_family(
    client: TestClient, stub_browser: StubBrowser
) -> None:
    job = client.post("/api/jobs", json={"kind": "family"}).json()
    assert job["request"] == {"id": "halo-l2-s", "source": "catalog"}
    wait_for(client, job["id"], at="jobs")
    assert stub_browser.calls == ["halo-l2-s"]


def test_solve_through_the_jobs_endpoint_is_the_same_job(
    client: TestClient, stub: StubSolver
) -> None:
    body = {"start": "distant_retrograde"}
    by_kind = client.post("/api/jobs", json={"kind": "solve", "request": body})
    assert by_kind.status_code == 202 and by_kind.json()["kind"] == "solve"
    direct = client.post("/api/solves", json=body).json()
    assert direct["id"] == by_kind.json()["id"]
    # Either address finds it.
    assert wait_for(client, direct["id"], at="jobs")["result"]["schema"] == SOLVE_SCHEMA
    assert client.get(f"/api/solves/{direct['id']}").json()["status"] == "done"
    assert len(stub.calls) == 1


@pytest.mark.parametrize(
    ("body", "code", "words"),
    [
        ({"kind": "family", "request": {"id": "atlantis"}}, "unknown_family", "'atlantis'"),
        ({"kind": "family", "request": {"source": "guesswork"}}, "invalid_request", "source"),
        (
            {"kind": "family", "request": {"id": "dpo", "source": "computed"}},
            "not_computable",
            "from the catalog only",
        ),
        ({"kind": "family", "request": {"branch": [1]}}, "invalid_value", "computed from"),
        ({"kind": "family", "request": {"branch": [-1]}}, "invalid_request", "branch"),
        (
            {"kind": "family", "request": {"source": "computed", "max_members": 3}},
            "invalid_value",
            "between 5 and 200",
        ),
        ({"kind": "family", "request": {"start": "dro"}}, "invalid_request", "start"),
        ({"kind": "horoscope"}, "invalid_request", "kind"),
        ({"request": {"id": "dro"}}, "invalid_request", "kind"),
        ({"kind": "solve", "request": {"start": "atlantis"}}, "unknown_start", "'atlantis'"),
    ],
)
def test_bad_jobs_are_422_with_a_reason(
    client: TestClient, stub_browser: StubBrowser, body: dict, code: str, words: str
) -> None:
    response = client.post("/api/jobs", json=body)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == code and words in error["message"]
    assert stub_browser.calls == []


def test_computed_family_request_reaches_the_browser(
    client: TestClient, stub_browser: StubBrowser
) -> None:
    asked = {"id": "halo-l2-s", "source": "computed", "branch": [2], "max_members": 40}
    job = client.post("/api/jobs", json={"kind": "family", "request": asked}).json()
    assert job["request"] == asked
    wait_for(client, job["id"], at="jobs")
    assert stub_browser.asked == [{"source": "computed", "branch": [2], "max_members": 40}]
    # Left out, the number of orbits takes its default.
    body = {"kind": "family", "request": {"id": "dro", "source": "computed"}}
    other = client.post("/api/jobs", json=body).json()
    assert other["request"] == {"id": "dro", "source": "computed", "branch": [], "max_members": 60}
    assert other["id"] != job["id"]


HALO_STATE = [1.0174951904669771, 0.0, -0.17877768687660633, 0.0, -0.09318115295200154, 0.0]


def test_tubes_are_a_job_that_ends_in_a_manifold_document(client: TestClient, flier) -> None:
    asked = {"state_nd": HALO_STATE, "period_days": 6.43, "kind": "stable", "name": "A halo"}
    response = client.post("/api/jobs", json={"kind": "manifold", "request": asked})
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "manifold"
    assert job["request"] == {**asked, "days": 120.0, "starts": 24}
    done = wait_for(client, job["id"], at="jobs")
    assert done["status"] == "done" and done["result"]["schema"] == "orbitect.manifold/1"
    assert flier.asked == [
        {
            "state": HALO_STATE,
            "period_days": 6.43,
            "kind": "stable",
            "days": 120.0,
            "starts": 24,
            "name": "A halo",
            "progress": flier.asked[0]["progress"],
            "time_limit_s": 180.0,
        }
    ]


@pytest.mark.parametrize(
    ("request_body", "code", "words"),
    [
        ({"period_days": 6.43}, "invalid_request", "state_nd"),
        ({"state_nd": HALO_STATE[:5], "period_days": 6.43}, "invalid_request", "state_nd"),
        ({"state_nd": HALO_STATE}, "invalid_request", "period_days"),
        (
            {"state_nd": HALO_STATE, "period_days": 6.43, "kind": "sideways"},
            "invalid_request",
            "kind",
        ),
        (
            {"state_nd": HALO_STATE, "period_days": 6.43, "days": 1000},
            "invalid_value",
            "between 5 and 365 days",
        ),
        (
            {"state_nd": HALO_STATE, "period_days": 6.43, "starts": 1},
            "invalid_value",
            "between 4 and 60",
        ),
        ({"state_nd": HALO_STATE, "period_days": -2}, "invalid_value", "positive"),
    ],
)
def test_bad_tubes_requests_are_422_with_a_reason(
    client: TestClient, flier, request_body: dict, code: str, words: str
) -> None:
    response = client.post("/api/jobs", json={"kind": "manifold", "request": request_body})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == code and words in error["message"]
    assert flier.asked == []


def test_trade_is_a_job_that_ends_in_a_trade_document(client: TestClient, comparer) -> None:
    response = client.post("/api/jobs", json={"kind": "trade"})
    assert response.status_code == 202
    job = response.json()
    # Left out, the trip is the default mission, with every kind and the usual limits.
    assert job["kind"] == "trade" and job["request"] == {
        **mission_document(Mission()),
        "flight_days": [60.0, 80.0, 100.0, 120.0, 150.0],
        "kinds": ["direct", "instant", "scanned", "shooting", "aimed"],
        "shooting_growth": 1000.0,
    }
    done = wait_for(client, job["id"], at="jobs")
    assert done["status"] == "done" and done["result"]["schema"] == "orbitect.trade/1"
    assert done["result"]["series"][0]["points"][0]["delta_v_ms"] == 264.6
    assert comparer.asked[0]["mission"] == Mission()
    assert comparer.asked[0]["shooting_growth"] == 1000.0
    body = {
        "kind": "trade",
        "request": {
            "start": "lyapunov_l1",
            "flight_days": [90],
            "kinds": ["aimed"],
            "shooting_growth": 100,
        },
    }
    other = client.post("/api/jobs", json=body).json()
    assert other["request"]["start"] == "lyapunov_l1" and other["request"]["kinds"] == ["aimed"]
    assert other["request"]["shooting_growth"] == 100.0
    assert other["id"] != job["id"]


@pytest.mark.parametrize(
    ("request_body", "code", "words"),
    [
        ({"flight_days": [9999]}, "invalid_value", "between 2 and 365 days"),
        ({"flight_days": []}, "invalid_request", "flight_days"),
        ({"kinds": ["teleport"]}, "invalid_request", "kinds"),
        ({"shooting_growth": 2}, "invalid_value", "growth over one shooting arc"),
        ({"start": "atlantis"}, "unknown_start", "'atlantis'"),
        ({"start": "low_prograde_eastern"}, "start_in_keepout", "inside the 62,112 km"),
    ],
)
def test_bad_trade_requests_are_422_with_a_reason(
    client: TestClient, comparer, request_body: dict, code: str, words: str
) -> None:
    response = client.post("/api/jobs", json={"kind": "trade", "request": request_body})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == code and words in error["message"]
    assert comparer.asked == []


def test_family_that_fails_carries_its_reason(client: TestClient) -> None:
    job = client.post("/api/jobs", json={"kind": "family", "request": {"id": "short-l5"}}).json()
    failed = wait_for(client, job["id"], at="jobs")
    assert failed["status"] == "failed" and failed["error"]["code"] == "time_limit"


def test_a_job_can_be_cancelled(client: TestClient, stub: StubSolver) -> None:
    stub.gate.clear()
    job = client.post("/api/solves", json={}).json()
    assert stub.started.wait(timeout=10.0)
    response = client.delete(f"/api/jobs/{job['id']}")
    assert response.status_code == 200 and response.json()["id"] == job["id"]
    stub.gate.set()
    ended = wait_for(client, job["id"], at="jobs")
    assert ended["status"] == "failed" and ended["error"]["code"] == "cancelled"
    assert client.delete("/api/jobs/nope").status_code == 404


def test_unknown_job_is_a_404(client: TestClient) -> None:
    response = client.get("/api/jobs/nope")
    assert response.status_code == 404
    assert response.json()["error"] == {
        "code": "unknown_job",
        "message": "There is no job with that id.",
    }


def test_real_family_end_to_end() -> None:
    with TestClient(create_app()) as real:
        job = real.post("/api/jobs", json={"kind": "family", "request": {"id": "lyapunov-l3"}})
        done = wait_for(real, job.json()["id"], at="jobs")
    assert done["status"] == "done", done["error"]
    family = done["result"]
    assert family["label"] == "L3 Lyapunov orbits" and family["summary"]["members"] == 8
    assert done["progress"]["message"] == "Measuring orbit 8 of 8"
    # L3 is on the far side of the Earth, so the small end of its family is the
    # whole Earth-Moon distance and more from the Moon.
    assert family["members"][0]["moon_closest_km"] > 500_000.0


def test_viewer_is_served_at_the_root(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert response.text == (STATIC_DIR / "index.html").read_text()
    # The API still answers unknown paths under /api with its own shape.
    assert client.get("/api/health").json()["status"] == "ok"


def test_api_only_app_has_no_viewer(stub: StubSolver) -> None:
    with TestClient(create_app(solver=stub, static_dir=None)) as bare:
        assert bare.get("/").status_code == 404
        assert bare.get("/api/health").status_code == 200


def test_real_solve_end_to_end_reproduces_the_reference() -> None:
    with TestClient(create_app()) as real:
        job = real.post("/api/solves", json={}).json()
        done = wait_for(real, job["id"])
    assert done["status"] == "done", done["error"]
    summary = done["result"]["summary"]
    # The reference escape: 264.7 m/s in the reference, 264.6 m/s here.
    assert summary["delta_v_ms"] == pytest.approx(264.7, rel=0.01)
    assert summary["passed"] is True
    assert summary["verdict"] == "The trajectory can be flown and is a local optimum"
    assert done["progress"]["stage"] == "verify"
    reports = done["result"]["reports"]
    assert [report["id"] for report in reports] == ["feasibility", "optimality"]
    assert all(check["passed"] for report in reports for check in report["checks"])


def test_the_hill_region_is_answered_at_once(client: TestClient) -> None:
    response = client.get("/api/hill", params={"jacobi_nd": 3.1})
    assert response.status_code == 200
    hill = response.json()
    assert hill["schema"] == HILL_SCHEMA and hill["exact"]
    assert hill["open"]["L2"] and not hill["open"]["L3"]
    assert len(hill["surface"]["triangles"]) > 1000


def test_a_hill_region_out_of_range_is_422_in_plain_words(client: TestClient) -> None:
    response = client.get("/api/hill", params={"jacobi_nd": 3.1, "samples": 200})
    assert response.status_code == 422
    assert "samples a side" in response.json()["error"]["message"]
    assert client.get("/api/hill").status_code == 422


def lyapunov_request(**more: object) -> dict:
    orbit = lyapunov(1, 3.15)
    asked = {"state_nd": orbit.x0.tolist(), "period_days": orbit.period_days}
    return {"kind": "transfers", "request": asked | {"family": "lyapunov-l1"} | more}


def test_free_transfers_are_a_job_that_ends_in_a_transfers_document(l1_transfers) -> None:
    asked: list[dict] = []

    def find_at_once(state, period_days, family, **settings):
        asked.append({"family": family, **settings})
        return l1_transfers

    with TestClient(create_app(finder=find_at_once)) as client:
        job = client.post("/api/jobs", json=lyapunov_request(member=4)).json()
        assert job["kind"] == "transfers" and job["request"]["member"] == 4
        done = wait_for(client, job["id"], at="jobs")
    assert done["status"] == "done", done["error"]
    assert done["result"]["schema"] == TRANSFERS_SCHEMA
    assert done["result"]["transfers"][0]["free"]
    assert asked[0]["family"] == "lyapunov-l1" and asked[0]["days"] == 30.0


@pytest.mark.parametrize(
    ("more", "words"),
    [
        ({"family": "dro"}, "Free transfers are offered between orbits around L1 and L2"),
        ({"days": 500.0}, "Each leg is flown for"),
        ({"colour": "red"}, "colour"),
    ],
)
def test_bad_transfer_requests_are_422_in_plain_words(
    client: TestClient, more: dict, words: str
) -> None:
    response = client.post("/api/jobs", json=lyapunov_request(**more))
    assert response.status_code == 422
    assert words in response.json()["error"]["message"]


def test_orbits_between_members_come_from_a_computed_family_only(client: TestClient) -> None:
    body = {"kind": "member", "request": {"family": {"id": "dro"}, "period_days": 7.0}}
    response = client.post("/api/jobs", json=body)
    assert response.status_code == 422
    assert "computed from the model" in response.json()["error"]["message"]


def test_earth_closed_forms_answer_at_once(client: TestClient) -> None:
    response = client.get("/api/earth", params={"to_altitude_km": 20200.0})
    assert response.status_code == 200
    document = response.json()
    assert document["schema"] == "orbitect.earth/1"
    assert document["request"]["to_altitude_km"] == 20200.0
    assert document["options"][0]["name"] == "Hohmann"
    refused = client.get("/api/earth", params={"to_altitude_km": 100.0})
    assert refused.status_code == 422
    assert "height must be between" in refused.json()["error"]["message"]


def test_earth_solves_are_a_job_kind(client: TestClient) -> None:
    from orbitect.apps.web.server import EarthJob

    job = EarthJob(kind="earth", request={"to_altitude_km": 20200.0})
    assert job.request.trip().to_altitude_km == 20200.0
    refused = client.post("/api/jobs", json={"kind": "earth", "request": {"mass_kg": -1.0}})
    assert refused.status_code == 422


def test_a_climb_question_is_a_job(client: TestClient) -> None:
    from orbitect.apps.web.server import ProblemJob

    job = ProblemJob(kind="problem", request={"question": "whole", "power": "lower"})
    climb = job.request.climb()
    assert climb.question == "whole" and climb.power == 0.1
    refused = client.post("/api/jobs", json={"kind": "problem", "request": {"power": "huge"}})
    assert refused.status_code == 422
    started = client.post("/api/jobs", json={"kind": "problem", "request": {"question": "choose"}})
    assert started.status_code == 202
    done = wait_for(client, started.json()["id"], at="jobs")
    assert done["result"]["schema"] == "orbitect.problem/1"


def test_a_transfer_between_orbits_is_a_job(client: TestClient) -> None:
    from orbitect.apps.web.server import DesignJob

    job = DesignJob(kind="design", request={"arrival": "low_lunar", "flight_days": [4.0]})
    pair = job.request.pair()
    assert pair.arrival == "low_lunar" and pair.flight_days == (4.0,)
    refused = client.post(
        "/api/jobs", json={"kind": "design", "request": {"arrival": "halo_l2_southern"}}
    )
    assert refused.status_code == 422
    assert "two different orbits" in refused.json()["error"]["message"]


def test_sizing_the_escapes_engine_is_a_job(client: TestClient) -> None:
    refused = client.post(
        "/api/jobs", json={"kind": "sizing", "request": {"levels_ms": [1000.0, 3000.0]}}
    )
    assert refused.status_code == 422
    assert "between 2,000 and 6,000 m/s" in refused.json()["error"]["message"]
    too_few = client.post("/api/jobs", json={"kind": "sizing", "request": {"levels_ms": [3000.0]}})
    assert too_few.status_code == 422


def test_leaving_for_good_is_a_job_refused_in_plain_words(client: TestClient) -> None:
    for request, message in (
        ({"orbit": "atlantis"}, "no orbit named"),
        ({"keepout_km": 10.0}, "at least the Moon's radius"),
        ({"mass_kg": 0.0}, "mass must be positive"),
    ):
        refused = client.post("/api/jobs", json={"kind": "disposal", "request": request})
        assert refused.status_code == 422, request
        assert message in refused.json()["error"]["message"]


def test_the_budget_is_answered_at_once(client: TestClient) -> None:
    body = {
        "legs": [
            {"name": "Arrive", "delta_v_ms": 237.6},
            {"name": "Leave", "delta_v_ms": 0.5, "margin_pct": 10, "check": "pass"},
        ],
        "propellant_kg": 50.0,
    }
    answer = client.post("/api/budget", json=body)
    assert answer.status_code == 200
    document = answer.json()
    assert document["schema"] == "orbitect.budget/1"
    assert document["rows"][0]["propellant_kg"] == pytest.approx(76.14, abs=0.01)
    assert document["summary"]["check"] == "fail"  # 76 kg is more than the 50 on board
    refused = client.post("/api/budget", json={"legs": []})
    assert refused.status_code == 422
    assert "Add at least one leg" in refused.json()["error"]["message"]


def test_the_arrival_leg_is_answered_at_once(client: TestClient) -> None:
    leg = client.get("/api/insertion", params={"v_infinity_kms": 0.9}).json()
    assert leg["delta_v_ms"] == pytest.approx(237.6, abs=0.1)
    refused = client.get("/api/insertion", params={"v_infinity_kms": 5.0})
    assert refused.status_code == 422


def test_station_keeping_jobs_refuse_an_orbit_it_is_not_offered_on(client: TestClient) -> None:
    refused = client.post(
        "/api/jobs", json={"kind": "keeping", "request": {"orbit": "distant_retrograde"}}
    )
    assert refused.status_code == 422
    assert "offered on" in refused.json()["error"]["message"]
    assert client.get("/api/options").json()["keeping_orbits"][0]["id"] == "nrho_9_2_l2_southern"


def test_learned_starts_refuse_numbers_outside_the_examples(client: TestClient) -> None:
    refused = client.post(
        "/api/jobs", json={"kind": "learned", "request": {"thrust_mms2": 3.0, "keepout_km": 60000}}
    )
    assert refused.status_code in (404, 422)


def test_a_longer_search_is_its_own_job() -> None:
    from orbitect.apps.web.jobs import search_task

    plain, longer = search_task(Mission()), search_task(Mission(), longer=True)
    assert plain.key != longer.key
    assert longer.time_factor == 2 * plain.time_factor
