"""The web API: endpoints, error shapes and one real solve end to end."""

import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from orbitect import __version__
from orbitect.apps.documents import (
    OPTIONS_SCHEMA,
    ORBIT_SCHEMA,
    SOLVE_SCHEMA,
    mission_document,
    options_document,
)
from orbitect.apps.missions import Mission
from orbitect.apps.web.server import STATIC_DIR, create_app

from stub_solver import StubSolver


def wait_for(client: TestClient, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/solves/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError(f"solve still {job['status']} after {timeout} s")


@pytest.fixture
def client(stub: StubSolver) -> Iterator[TestClient]:
    with TestClient(create_app(solver=stub)) as client:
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
        "vehicle": {"mass_kg": 500.0, "thrust_n": 2.0, "exhaust_velocity_ms": 2200.0},
        "options": {"keepout_km": 40000.0, "max_days": 90.0, "free_departure": True},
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
        ({"options": {"max_days": 9999}}, "invalid_value", "between 2 and 365 days"),
        ({"start": "low_prograde_eastern"}, "start_in_keepout", "inside the 62,112 km"),
        ({"options": {"max_days": "soon"}}, "invalid_request", "options.max_days"),
        ({"options": {"free_departure": "maybe"}}, "invalid_request", "options.free_departure"),
        ({"vehicle": {"colour": "red"}}, "invalid_request", "vehicle.colour"),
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
