"""Progress reports and time limits for long computations.

Every engine call that can run for more than a few seconds takes the same two
optional settings:

``max_seconds``
    A wall-clock limit. The work is done in units (one candidate flown, one
    family member found), and the clock is checked between units, so a call
    stops within one unit of the limit. It then returns what it has, marked as
    not complete, instead of raising: a partial scan or half a family is still
    worth showing.

``progress``
    A callable that is handed a :class:`ProgressUpdate` after each unit of work. It is
    how a front end draws a progress bar or a result that fills in.

:func:`orbitect.optimize.refine.solve` predates this convention and keeps its
own names: ``max_seconds`` and ``callback``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["ProgressCallback", "ProgressUpdate", "TimeLimitReachedError", "Watch"]


@dataclass(frozen=True)
class ProgressUpdate:
    """One update from a running computation.

    Attributes
    ----------
    done : int
        Units of work finished so far.
    total : int or None
        Units of work in all, where that is known in advance. None for a walk
        along a family, which ends when the family does.
    message : str
        What just finished, as a plain sentence fragment.
    elapsed_s : float
        Seconds since the computation began.
    """

    done: int
    total: int | None
    message: str
    elapsed_s: float

    @property
    def fraction(self) -> float | None:
        """Share of the work finished, from 0 to 1; None where the total is not known."""
        if self.total is None or self.total <= 0:
            return None
        return min(1.0, self.done / self.total)


ProgressCallback = Callable[[ProgressUpdate], None]


class TimeLimitReachedError(RuntimeError):
    """A time limit ran out before there was anything to return."""


class Watch:
    """A clock for one computation: reports progress and says when time is up.

    Parameters
    ----------
    max_seconds : float, optional
        Wall-clock limit in seconds. None for no limit.
    progress : callable, optional
        Called with a :class:`ProgressUpdate` at each :meth:`tell`.
    """

    def __init__(
        self, max_seconds: float | None = None, progress: ProgressCallback | None = None
    ) -> None:
        if max_seconds is not None and not max_seconds > 0.0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
        self.max_seconds = max_seconds
        self.progress = progress
        self._started = time.monotonic()

    @property
    def elapsed(self) -> float:
        """Seconds since the watch was started."""
        return time.monotonic() - self._started

    @property
    def expired(self) -> bool:
        """True once the time limit has run out."""
        return self.max_seconds is not None and self.elapsed >= self.max_seconds

    @property
    def remaining(self) -> float | None:
        """Seconds left of the limit, never below a millisecond; None if there is no limit."""
        if self.max_seconds is None:
            return None
        return max(1e-3, self.max_seconds - self.elapsed)

    @property
    def reason(self) -> str:
        """A plain sentence fragment saying that the limit was reached."""
        return f"the time limit of {self.max_seconds:g} s was reached"

    def tell(self, done: int, total: int | None, message: str) -> None:
        """Report one finished unit of work."""
        if self.progress is not None:
            self.progress(ProgressUpdate(done, total, message, self.elapsed))
