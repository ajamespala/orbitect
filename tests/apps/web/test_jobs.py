"""The background queue: one solve at a time, repeated requests reuse a job."""

import logging
import time

import pytest

from orbitect.apps.documents import SOLVE_SCHEMA, mission_document
from orbitect.apps.missions import Mission
from orbitect.apps.web.jobs import Job, JobQueue, QueueFullError

from stub_solver import StubSolver


def wait_for(job: Job, queue: JobQueue, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        document = queue.document(job)
        if document["status"] in ("done", "failed"):
            return document
        time.sleep(0.005)
    raise AssertionError(f"job still {queue.document(job)['status']} after {timeout} s")


@pytest.fixture
def queue(stub: StubSolver):
    queue = JobQueue(stub, time_limit_s=42.0, max_waiting=3, max_kept=2)
    yield queue
    stub.gate.set()
    queue.close()


def test_job_runs_to_done_with_a_solve_document(queue: JobQueue, stub: StubSolver) -> None:
    job = queue.submit(Mission())
    done = wait_for(job, queue)
    assert done["id"] == job.id and done["status"] == "done" and done["error"] is None
    assert done["request"] == mission_document(Mission())
    assert done["result"]["schema"] == SOLVE_SCHEMA
    assert done["result"]["summary"]["passed"] is True
    assert done["elapsed_s"] >= 0.0
    assert done["progress"] == {
        "stage": "verify",
        "message": "Flying it through the propagator to check",
        "delta_v_ms": None,
        "nodes": None,
    }
    assert stub.time_limits == [42.0]
    assert queue.get(job.id) is job and queue.get("nope") is None


def test_job_reports_queued_then_running(queue: JobQueue, stub: StubSolver) -> None:
    stub.gate.clear()
    first = queue.submit(Mission())
    second = queue.submit(Mission(max_days=60.0))
    assert stub.started.wait(timeout=10.0)
    running, waiting = queue.document(first), queue.document(second)
    assert running["status"] == "running" and running["result"] is None
    assert running["progress"] == {
        "stage": "optimize",
        "message": "Optimizing the departure: 265.2 m/s",
        "delta_v_ms": 265.2,
        "nodes": 61,
    }
    assert running["elapsed_s"] >= 0.0
    # One at a time: the second has not started.
    assert waiting["status"] == "queued" and waiting["elapsed_s"] is None
    assert stub.calls == [Mission()]
    stub.gate.set()
    assert wait_for(second, queue)["status"] == "done"
    assert stub.calls == [Mission(), Mission(max_days=60.0)]


def test_same_mission_reuses_its_job(queue: JobQueue, stub: StubSolver) -> None:
    first = queue.submit(Mission())
    wait_for(first, queue)
    assert queue.submit(Mission()) is first
    assert queue.submit(Mission(max_days=60.0)) is not first
    wait_for(queue.submit(Mission(max_days=60.0)), queue)
    assert len(stub.calls) == 2


def test_no_trajectory_fails_in_plain_words_and_can_be_retried(
    queue: JobQueue, stub: StubSolver
) -> None:
    hopeless = Mission(max_days=13.0)
    job = queue.submit(hopeless)
    failed = wait_for(job, queue)
    assert failed["status"] == "failed" and failed["result"] is None
    assert failed["error"]["code"] == "no_trajectory"
    assert failed["error"]["message"].startswith("No trajectory was found.")
    # A failed job is not reused: asking again tries again.
    assert queue.submit(hopeless) is not job


def test_unexpected_error_is_logged_not_leaked(
    queue: JobQueue, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="orbitect.apps.web.jobs"):
        failed = wait_for(queue.submit(Mission(max_days=17.0)), queue)
    assert failed["error"]["code"] == "internal_error"
    assert "stub bug" not in failed["error"]["message"]
    assert "ZeroDivisionError" in caplog.text


def test_queue_refuses_work_when_full(queue: JobQueue, stub: StubSolver) -> None:
    stub.gate.clear()
    for days in (20.0, 21.0, 22.0):
        queue.submit(Mission(max_days=days))
    with pytest.raises(QueueFullError):
        queue.submit(Mission(max_days=23.0))
    # A mission already waiting is still answered with its job.
    assert queue.submit(Mission(max_days=21.0)).mission.max_days == 21.0


def test_old_finished_jobs_are_dropped(queue: JobQueue) -> None:
    jobs = [queue.submit(Mission(max_days=days)) for days in (30.0, 31.0, 32.0)]
    for job in jobs:
        wait_for(job, queue)
    # max_kept is 2: the oldest finished job is gone, the newer two remain.
    assert queue.get(jobs[0].id) is None
    assert queue.get(jobs[1].id) is jobs[1] and queue.get(jobs[2].id) is jobs[2]


def test_closing_abandons_the_running_solve(queue: JobQueue, stub: StubSolver) -> None:
    stub.gate.clear()
    running = queue.submit(Mission())
    waiting = queue.submit(Mission(max_days=60.0))
    assert stub.started.wait(timeout=10.0)
    queue.close()
    stub.gate.set()
    stopped = wait_for(running, queue)
    assert stopped["status"] == "failed" and stopped["error"]["code"] == "stopped"
    # The one that never started stays queued and is never run.
    assert queue.document(waiting)["status"] == "queued"
    assert stub.calls == [Mission()]
