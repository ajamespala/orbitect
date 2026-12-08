"""The background queue: one job at a time, repeated requests reuse a job."""

import logging
import time

import pytest

from orbitect.apps.documents import FAMILY_SCHEMA, SOLVE_SCHEMA, mission_document
from orbitect.apps.missions import Mission, MissionError
from orbitect.apps.web.jobs import (
    TRADE_TIME_FACTOR,
    Job,
    JobQueue,
    QueueFullError,
    Task,
    family_task,
    manifold_task,
    solve_task,
    trade_task,
)
from orbitect.orbits.catalog import load_orbit

from stub_solver import StubBrowser, StubSolver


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
    queue = JobQueue(time_limit_s=42.0, max_waiting=3, max_kept=2)
    yield queue
    stub.gate.set()
    queue.close()


@pytest.fixture
def solving(stub: StubSolver):
    """Make the task that solves a mission with the stand-in solver."""

    def task(mission: Mission | None = None, **changes: float) -> Task:
        return solve_task(mission or Mission(**changes), stub)

    return task


def test_job_runs_to_done_with_a_solve_document(
    queue: JobQueue, stub: StubSolver, solving
) -> None:
    job = queue.submit(solving())
    done = wait_for(job, queue)
    assert done["id"] == job.id and done["status"] == "done" and done["error"] is None
    assert done["request"] == mission_document(Mission())
    assert done["result"]["schema"] == SOLVE_SCHEMA
    assert done["result"]["summary"]["passed"] is True
    assert done["elapsed_s"] >= 0.0
    assert done["kind"] == "solve"
    assert done["progress"] == {
        "stage": "verify",
        "message": "Flying it through the propagator to check",
        "delta_v_ms": None,
        "nodes": None,
        "fraction": None,
    }
    assert stub.time_limits == [42.0]
    assert queue.get(job.id) is job and queue.get("nope") is None


def test_job_reports_queued_then_running(queue: JobQueue, stub: StubSolver, solving) -> None:
    stub.gate.clear()
    first = queue.submit(solving())
    second = queue.submit(solving(max_days=60.0))
    assert stub.started.wait(timeout=10.0)
    running, waiting = queue.document(first), queue.document(second)
    assert running["status"] == "running" and running["result"] is None
    assert running["progress"] == {
        "stage": "optimize",
        "message": "Optimizing the departure: 265.2 m/s",
        "delta_v_ms": 265.2,
        "nodes": 61,
        "fraction": None,
    }
    assert running["elapsed_s"] >= 0.0
    # One at a time: the second has not started.
    assert waiting["status"] == "queued" and waiting["elapsed_s"] is None
    assert stub.calls == [Mission()]
    stub.gate.set()
    assert wait_for(second, queue)["status"] == "done"
    assert stub.calls == [Mission(), Mission(max_days=60.0)]


def test_same_mission_reuses_its_job(queue: JobQueue, stub: StubSolver, solving) -> None:
    first = queue.submit(solving())
    wait_for(first, queue)
    assert queue.submit(solving()) is first
    assert queue.submit(solving(max_days=60.0)) is not first
    wait_for(queue.submit(solving(max_days=60.0)), queue)
    assert len(stub.calls) == 2


def test_no_trajectory_fails_in_plain_words_and_can_be_retried(
    queue: JobQueue, stub: StubSolver, solving
) -> None:
    hopeless = Mission(max_days=13.0)
    job = queue.submit(solving(hopeless))
    failed = wait_for(job, queue)
    assert failed["status"] == "failed" and failed["result"] is None
    assert failed["error"]["code"] == "no_trajectory"
    assert failed["error"]["message"].startswith("No trajectory was found.")
    # A failed job is not reused: asking again tries again.
    assert queue.submit(solving(hopeless)) is not job


def test_unexpected_error_is_logged_not_leaked(
    queue: JobQueue, caplog: pytest.LogCaptureFixture, solving
) -> None:
    with caplog.at_level(logging.ERROR, logger="orbitect.apps.web.jobs"):
        failed = wait_for(queue.submit(solving(max_days=17.0)), queue)
    assert failed["error"]["code"] == "internal_error"
    assert "stub bug" not in failed["error"]["message"]
    assert "ZeroDivisionError" in caplog.text


def test_queue_refuses_work_when_full(queue: JobQueue, stub: StubSolver, solving) -> None:
    stub.gate.clear()
    for days in (20.0, 21.0, 22.0):
        queue.submit(solving(max_days=days))
    with pytest.raises(QueueFullError):
        queue.submit(solving(max_days=23.0))
    # A mission already waiting is still answered with its job.
    assert queue.submit(solving(max_days=21.0)).task.request["options"]["max_days"] == 21.0


def test_old_finished_jobs_are_dropped(queue: JobQueue, solving) -> None:
    jobs = [queue.submit(solving(max_days=days)) for days in (30.0, 31.0, 32.0)]
    for job in jobs:
        wait_for(job, queue)
    # max_kept is 2: the oldest finished job is gone, the newer two remain.
    assert queue.get(jobs[0].id) is None
    assert queue.get(jobs[1].id) is jobs[1] and queue.get(jobs[2].id) is jobs[2]


def test_closing_abandons_the_running_solve(queue: JobQueue, stub: StubSolver, solving) -> None:
    stub.gate.clear()
    running = queue.submit(solving())
    waiting = queue.submit(solving(max_days=60.0))
    assert stub.started.wait(timeout=10.0)
    queue.close()
    stub.gate.set()
    stopped = wait_for(running, queue)
    assert stopped["status"] == "failed" and stopped["error"]["code"] == "stopped"
    # The one that never started stays queued and is never run.
    assert queue.document(waiting)["status"] == "queued"
    assert stub.calls == [Mission()]


def test_a_family_is_a_job_on_the_same_queue(
    queue: JobQueue, stub: StubSolver, stub_browser: StubBrowser, solving
) -> None:
    stub.gate.clear()
    solve = queue.submit(solving())
    family = queue.submit(family_task("dro", stub_browser))
    assert stub.started.wait(timeout=10.0)
    # One worker for every kind of job: the family waits behind the solve.
    assert queue.document(family)["status"] == "queued" and stub_browser.calls == []
    stub.gate.set()
    done = wait_for(family, queue)
    assert done["kind"] == "family" and done["status"] == "done"
    assert done["request"] == {"id": "dro", "source": "catalog"}
    assert done["result"]["schema"] == FAMILY_SCHEMA and done["result"]["id"] == "dro"
    assert done["progress"] == {
        "stage": "measure",
        "message": "Measuring orbit 3 of 8",
        "delta_v_ms": None,
        "nodes": None,
        "fraction": 0.25,
    }
    assert wait_for(solve, queue)["result"]["schema"] == SOLVE_SCHEMA
    # The same family again is the same job; another family is new work.
    assert queue.submit(family_task("dro", stub_browser)) is family
    assert queue.submit(family_task("halo-l2-s", stub_browser)) is not family
    assert stub_browser.calls[0] == "dro"


def test_a_family_that_runs_out_of_time_fails_in_plain_words(
    queue: JobQueue, stub_browser: StubBrowser
) -> None:
    failed = wait_for(queue.submit(family_task("short-l5", stub_browser)), queue)
    assert failed["status"] == "failed" and failed["error"]["code"] == "time_limit"
    assert "42 seconds" in failed["error"]["message"]


def test_an_unknown_family_is_refused_before_it_is_queued(stub_browser: StubBrowser) -> None:
    with pytest.raises(MissionError, match="no orbit family named 'atlantis'"):
        family_task("atlantis", stub_browser)
    assert stub_browser.calls == []


def test_tasks_with_the_same_request_are_the_same_work(stub: StubSolver) -> None:
    assert solve_task(Mission(), stub).key == solve_task(Mission(), stub).key
    assert solve_task(Mission(), stub).key != solve_task(Mission(max_days=60.0), stub).key
    assert solve_task(Mission(), stub).kind == "solve"
    # The electric engine is three solves in a row and gets three time limits.
    assert solve_task(Mission(), stub).time_factor == 1.0
    assert solve_task(Mission(engine="electric"), stub).time_factor == 3.0


def test_a_computed_family_and_its_branches_are_different_work(stub_browser: StubBrowser) -> None:
    catalog = family_task("halo-l2-s", stub_browser)
    computed = family_task("halo-l2-s", stub_browser, source="computed")
    branch = family_task("halo-l2-s", stub_browser, source="computed", branch=[2])
    fewer = family_task("halo-l2-s", stub_browser, source="computed", max_members=30)
    assert len({task.key for task in (catalog, computed, branch, fewer)}) == 4
    assert computed.request == {
        "id": "halo-l2-s",
        "source": "computed",
        "branch": [],
        "max_members": 60,
    }
    assert branch.request["branch"] == [2] and fewer.request["max_members"] == 30
    branch.run(lambda _: None, 5.0)
    assert stub_browser.asked == [{"source": "computed", "branch": [2], "max_members": 60}]


@pytest.mark.parametrize(
    ("asked", "code"),
    [
        ({"family_id": "vertical-l1", "source": "computed"}, "not_computable"),
        ({"family_id": "dro", "branch": [0]}, "invalid_value"),
        ({"family_id": "dro", "source": "computed", "max_members": 1000}, "invalid_value"),
    ],
)
def test_a_family_that_cannot_be_had_is_refused_before_it_is_queued(
    stub_browser: StubBrowser, asked: dict, code: str
) -> None:
    with pytest.raises(MissionError) as refused:
        family_task(browser=stub_browser, **asked)
    assert refused.value.code == code and stub_browser.calls == []


def test_tubes_are_a_job_on_the_same_queue(queue: JobQueue, flier) -> None:
    halo = load_orbit("halo_l2_southern")
    task = manifold_task(list(halo.x0), halo.period_days, kind="stable", flier=flier)
    assert task.kind == "manifold"
    assert task.request == {
        "state_nd": list(halo.x0),
        "period_days": halo.period_days,
        "kind": "stable",
        "days": 120.0,
        "starts": 24,
        "name": "orbit",
    }
    done = wait_for(queue.submit(task), queue)
    assert done["kind"] == "manifold" and done["status"] == "done"
    assert done["result"]["schema"] == "orbitect.manifold/1"
    assert flier.asked[0]["kind"] == "stable" and flier.asked[0]["time_limit_s"] == 42.0
    # Leaving and arriving are different work; so is another orbit.
    other = manifold_task(list(halo.x0), halo.period_days, flier=flier)
    assert other.key != task.key
    with pytest.raises(MissionError, match="between 5 and 365 days"):
        manifold_task(list(halo.x0), halo.period_days, days=1000.0, flier=flier)


def test_a_trade_is_a_job_with_a_longer_time_limit(queue: JobQueue, comparer) -> None:
    task = trade_task(Mission(), [150.0, 60.0], comparer, kinds=["direct", "aimed"])
    assert task.kind == "trade" and task.time_factor == TRADE_TIME_FACTOR == 5.0
    assert task.request == {
        **mission_document(Mission()),
        "flight_days": [60.0, 150.0],
        "kinds": ["direct", "aimed"],
        "shooting_growth": 1000.0,
    }
    done = wait_for(queue.submit(task), queue)
    assert done["kind"] == "trade" and done["status"] == "done"
    assert done["result"]["schema"] == "orbitect.trade/1"
    # Five of the queue's 42-second limits: a trade is several solves in a row.
    assert comparer.asked[0]["time_limit_s"] == 210.0
    assert comparer.asked[0]["kinds"] == ["direct", "aimed"]
    assert trade_task(Mission(), [60.0], comparer).key != task.key
    with pytest.raises(MissionError, match="between 2 and 365 days"):
        trade_task(Mission(), [9999.0], comparer)


def test_cancelling_frees_the_worker_for_the_next_job(
    queue: JobQueue, stub: StubSolver, solving
) -> None:
    stub.gate.clear()
    running = queue.submit(solving())
    waiting = queue.submit(solving(max_days=60.0))
    behind = queue.submit(solving(max_days=61.0))
    assert stub.started.wait(timeout=10.0)
    # A job that is waiting never runs.
    assert queue.cancel(waiting.id) is waiting
    assert queue.document(waiting)["status"] == "failed"
    assert queue.document(waiting)["error"] == {
        "code": "cancelled",
        "message": "The work was set aside before it finished.",
    }
    # A running one stops at its next progress update, and the next job runs.
    assert queue.cancel(running.id) is running
    stub.gate.set()
    assert wait_for(running, queue)["error"]["code"] == "cancelled"
    assert wait_for(behind, queue)["status"] == "done"
    assert [mission.max_days for mission in stub.calls] == [120.0, 61.0]
    # A finished job is left alone, an unknown one is not there, and a cancelled
    # mission asked for again is new work.
    assert queue.cancel(behind.id) is behind and queue.document(behind)["status"] == "done"
    assert queue.cancel("nope") is None
    assert queue.submit(solving(max_days=60.0)) is not waiting
