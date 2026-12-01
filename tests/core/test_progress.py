"""Progress reports and time limits shared by the long-running calls."""

import time

import pytest

from orbitect.core.progress import ProgressUpdate, TimeLimitReachedError, Watch


def test_progress_knows_its_share_of_the_work() -> None:
    assert ProgressUpdate(3, 12, "burn 3 of 12", 1.5).fraction == pytest.approx(0.25)
    assert ProgressUpdate(15, 12, "over", 1.5).fraction == 1.0
    # A walk along a family has no total: it ends when the family does.
    assert ProgressUpdate(3, None, "member 3", 1.5).fraction is None
    assert ProgressUpdate(0, 0, "nothing to do", 0.0).fraction is None


def test_watch_reports_and_expires() -> None:
    seen: list[ProgressUpdate] = []
    watch = Watch(progress=seen.append)
    assert not watch.expired
    assert watch.remaining is None
    watch.tell(1, 4, "first")
    watch.tell(2, 4, "second")
    assert [(update.done, update.total, update.message) for update in seen] == [
        (1, 4, "first"),
        (2, 4, "second"),
    ]
    assert 0.0 <= seen[0].elapsed_s <= seen[1].elapsed_s

    brief = Watch(max_seconds=0.02)
    assert not brief.expired
    assert 0.0 < brief.remaining <= 0.02  # type: ignore[operator]
    time.sleep(0.03)
    assert brief.expired
    # What is left never reaches zero, so it can be handed on as a limit.
    assert brief.remaining == pytest.approx(1e-3)
    assert brief.reason == "the time limit of 0.02 s was reached"
    # With nobody listening, telling is free.
    Watch().tell(1, 1, "unheard")


def test_watch_refuses_a_limit_that_is_not_positive() -> None:
    with pytest.raises(ValueError, match="max_seconds must be positive"):
        Watch(max_seconds=0.0)
    assert issubclass(TimeLimitReachedError, RuntimeError)
