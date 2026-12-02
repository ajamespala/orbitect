r"""Time scales and epochs: UTC, TAI, TT and TDB.

A trajectory in the CR3BP has no date. One in the real system does, and "when"
has more than one answer, because several clocks are in use:

TAI
    International Atomic Time: SI seconds counted on the Earth's surface, with
    no interruptions. Every other scale here is defined from it.
UTC
    Civil time. It ticks with TAI but is held within 0.9 s of the Earth's
    rotation by leap seconds, so it lags TAI by a whole number of seconds that
    has grown from 10 in 1972 to 37 since 2017:
    :math:`\mathrm{UTC} = \mathrm{TAI} - \Delta AT`.
TT
    Terrestrial Time, the uniform scale of geocentric ephemerides:
    :math:`\mathrm{TT} = \mathrm{TAI} + 32.184\ \mathrm{s}` exactly.
TDB
    Barycentric Dynamical Time, the time argument of JPL's planetary
    ephemerides and of SPICE ("ephemeris time"). A clock on the Earth runs
    fast and slow over the year as the Earth's speed and its depth in the
    Sun's potential change, so TDB differs from TT by a periodic term of at
    most 1.7 ms:

    .. math::

        \mathrm{TDB} - \mathrm{TT} = K \sin E, \qquad
        E = M + e_b \sin M, \qquad M = M_0 + M_1\, t,

    with :math:`K = 1.657\times10^{-3}` s, :math:`e_b = 1.671\times10^{-2}`,
    :math:`M_0 = 6.239996` rad and :math:`M_1 = 1.99096871\times10^{-7}`
    rad/s, and :math:`t` in seconds past J2000. These are the constants of
    NAIF's leap-second kernel, so an :class:`Epoch` agrees with SPICE to the
    rounding of a float. The formula is good to about 30 microseconds of the
    full relativistic expression.

An :class:`Epoch` is a moment, stored as TDB seconds past J2000 (2000-01-01
12:00:00 TDB), the number SPICE calls ET. It is built from and read out in any
scale.

**Pitfalls.**

- **Leap seconds are announced, not computed.** The table here ends with the
  one at the start of 2017. A date after a later leap second would be off by a
  whole second until the table is extended; :func:`leap_seconds` shows what is
  known, and ``LEAP_SECONDS`` can be appended to.
- **UTC before 1972** was defined differently (with rate offsets) and is not
  supported: such dates are refused.
- **A float holds about 0.1 microseconds** at dates near 2026. That is 0.1 mm
  for a vehicle moving at 1 km/s, far below any model error here, and it is
  the limit of this representation.
- **A day is not always 86,400 s of UTC.** Differences between epochs are in
  seconds of TDB; never difference calendar fields.

Lunar time is not implemented. The IAU defined a Lunar Coordinate Time (TCL)
in 2024, and NASA's Coordinated Lunar Time strategy was not public when this
was written; nothing here anticipates it.

Reference: Kaplan, *The IAU Resolutions on Astronomical Reference Systems,
Time Scales, and Earth Rotation Models*, USNO Circular 179 (2005).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal, overload

__all__ = ["J2000_JD", "LEAP_SECONDS", "Epoch", "leap_seconds", "tdb_minus_tt"]

Scale = Literal["utc", "tai", "tt", "tdb"]

#: Julian date of the J2000 epoch, 2000-01-01 12:00:00, in any scale.
J2000_JD = 2451545.0
#: TT minus TAI, in s, exact by definition.
TT_MINUS_TAI = 32.184
_DAY = 86400.0

#: Dates (UTC) from which each value of TAI minus UTC, in s, applies.
LEAP_SECONDS: list[tuple[date, float]] = [
    (date(1972, 1, 1), 10.0),
    (date(1972, 7, 1), 11.0),
    (date(1973, 1, 1), 12.0),
    (date(1974, 1, 1), 13.0),
    (date(1975, 1, 1), 14.0),
    (date(1976, 1, 1), 15.0),
    (date(1977, 1, 1), 16.0),
    (date(1978, 1, 1), 17.0),
    (date(1979, 1, 1), 18.0),
    (date(1980, 1, 1), 19.0),
    (date(1981, 7, 1), 20.0),
    (date(1982, 7, 1), 21.0),
    (date(1983, 7, 1), 22.0),
    (date(1985, 7, 1), 23.0),
    (date(1988, 1, 1), 24.0),
    (date(1990, 1, 1), 25.0),
    (date(1991, 1, 1), 26.0),
    (date(1992, 7, 1), 27.0),
    (date(1993, 7, 1), 28.0),
    (date(1994, 7, 1), 29.0),
    (date(1996, 1, 1), 30.0),
    (date(1997, 7, 1), 31.0),
    (date(1999, 1, 1), 32.0),
    (date(2006, 1, 1), 33.0),
    (date(2009, 1, 1), 34.0),
    (date(2012, 7, 1), 35.0),
    (date(2015, 7, 1), 36.0),
    (date(2017, 1, 1), 37.0),
]

# Constants of the TDB - TT formula, as in NAIF's leap-second kernel.
_K = 1.657e-3
_EB = 1.671e-2
_M0 = 6.239996
_M1 = 1.99096871e-7


def _days_from_j2000(day: date) -> int:
    """Whole days from 2000-01-01 to ``day``."""
    return day.toordinal() - date(2000, 1, 1).toordinal()


def leap_seconds(day: date) -> float:
    """TAI minus UTC on a UTC calendar day, in s.

    Parameters
    ----------
    day : datetime.date
        A UTC calendar date, 1972 or later.

    Returns
    -------
    float
        The whole number of seconds UTC lags TAI during that day.

    Raises
    ------
    ValueError
        For a date before 1972, when UTC was defined differently.
    """
    if day < LEAP_SECONDS[0][0]:
        raise ValueError("UTC before 1972 is not supported")
    value = LEAP_SECONDS[0][1]
    for start, offset in LEAP_SECONDS:
        if day >= start:
            value = offset
    return value


def _utc_day_start(days: int) -> float:
    """TAI clock reading, in s since 2000-01-01 00:00:00, at which a UTC day begins."""
    day = date.fromordinal(date(2000, 1, 1).toordinal() + days)
    # Days before 1972 are only ever probed while searching for the right day.
    return days * _DAY + leap_seconds(max(day, LEAP_SECONDS[0][0]))


def tdb_minus_tt(seconds: float) -> float:
    """TDB minus TT, in s, at a moment given in seconds past J2000.

    The moment may be given in TT or in TDB: the two differ by under 2 ms, over
    which this difference changes by less than a nanosecond.
    """
    mean = _M0 + _M1 * seconds
    return _K * math.sin(mean + _EB * math.sin(mean))


def _tdb_from_tt(tt: float) -> float:
    return tt + tdb_minus_tt(tt)


def _tt_from_tdb(tdb: float) -> float:
    # Fixed point; converges in two steps because the term changes so slowly.
    tt = tdb
    for _ in range(3):
        tt = tdb - tdb_minus_tt(tt)
    return tt


@dataclass(frozen=True, order=True)
class Epoch:
    """A moment in time.

    Parameters
    ----------
    tdb : float
        TDB seconds past J2000 (2000-01-01 12:00:00 TDB). SPICE's ET.

    Examples
    --------
    >>> launch = Epoch.from_utc("2026-12-01T00:00:00")
    >>> round(launch.tdb, 3)
    849355269.183
    >>> (launch + 86400.0).utc()
    '2026-12-02T00:00:00.000'
    """

    tdb: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.tdb):
            raise ValueError(f"an epoch must be finite, got {self.tdb!r}")

    # --- Construction -------------------------------------------------------------

    @classmethod
    def from_seconds(cls, seconds: float, scale: Scale = "tdb") -> Epoch:
        """Build from seconds past 2000-01-01 12:00:00 of a scale.

        Parameters
        ----------
        seconds : float
            Seconds past J2000 as counted in ``scale``. For UTC this is the
            SI seconds elapsed since 2000-01-01 12:00:00 UTC, leap seconds
            included.
        scale : {"tdb", "tt", "tai", "utc"}
            The scale ``seconds`` is counted in.
        """
        if scale == "tdb":
            return cls(float(seconds))
        if scale == "tt":
            return cls(_tdb_from_tt(float(seconds)))
        if scale == "tai":
            return cls(_tdb_from_tt(float(seconds) + TT_MINUS_TAI))
        if scale == "utc":
            # 2000-01-01 12:00:00 UTC is 32 s behind TAI.
            return cls(_tdb_from_tt(float(seconds) + 32.0 + TT_MINUS_TAI))
        raise ValueError(f"scale must be 'tdb', 'tt', 'tai' or 'utc', got {scale!r}")

    @classmethod
    def from_calendar(
        cls,
        year: int,
        month: int,
        day: int,
        hour: int = 0,
        minute: int = 0,
        second: float = 0.0,
        scale: Scale = "utc",
    ) -> Epoch:
        """Build from a calendar date and a time of day in a scale.

        Parameters
        ----------
        year, month, day : int
            Gregorian calendar date.
        hour, minute : int
            Time of day.
        second : float
            Seconds, with any fraction. In UTC, 60 and above is allowed only
            during a leap second.
        scale : {"utc", "tai", "tt", "tdb"}
            The scale the date and time are given in.
        """
        if not (0 <= hour < 24 and 0 <= minute < 60 and 0.0 <= second < 61.0):
            raise ValueError("time of day out of range")
        calendar_day = date(year, month, day)
        days = _days_from_j2000(calendar_day)
        of_day = 3600.0 * hour + 60.0 * minute + second
        if scale == "utc":
            offset = leap_seconds(calendar_day)
            if second >= 60.0:
                next_day = date.fromordinal(calendar_day.toordinal() + 1)
                in_leap = hour == 23 and minute == 59 and leap_seconds(next_day) > offset
                if not in_leap:
                    raise ValueError("second 60 is valid only during a leap second")
            tai = days * _DAY - 0.5 * _DAY + of_day + offset
            return cls.from_seconds(tai, "tai")
        if second >= 60.0:
            raise ValueError("second must be below 60 outside UTC")
        return cls.from_seconds(days * _DAY - 0.5 * _DAY + of_day, scale)

    @classmethod
    def from_utc(cls, text: str) -> Epoch:
        """Build from a UTC date and time in ISO 8601 form.

        Parameters
        ----------
        text : str
            ``YYYY-MM-DD``, ``YYYY-MM-DDTHH:MM`` or ``YYYY-MM-DDTHH:MM:SS.fff``,
            with ``T`` or a space between date and time and an optional
            trailing ``Z``. Other time zones are refused.
        """
        return cls._parse(text, "utc")

    @classmethod
    def _parse(cls, text: str, scale: Scale) -> Epoch:
        body = text.strip()
        if body.endswith(("Z", "z")):
            body = body[:-1]
        day_part, _, time_part = body.replace("T", " ").partition(" ")
        try:
            year, month, day = (int(v) for v in day_part.split("-"))
            fields = time_part.split(":") if time_part else []
            if len(fields) > 3 or "+" in time_part:
                raise ValueError
            hour = int(fields[0]) if fields else 0
            minute = int(fields[1]) if len(fields) > 1 else 0
            second = float(fields[2]) if len(fields) > 2 else 0.0
        except ValueError:
            raise ValueError(f"not a date and time this reads: {text!r}") from None
        return cls.from_calendar(year, month, day, hour, minute, second, scale)

    @classmethod
    def from_jd(cls, jd: float, scale: Scale = "tdb") -> Epoch:
        """Build from a Julian date in a scale.

        A Julian date near the present holds time to about 40 microseconds in
        a float; prefer :meth:`from_calendar` or :meth:`from_seconds`. A UTC
        Julian date is ambiguous during a leap second and is read as if every
        day had 86,400 s.
        """
        seconds = (float(jd) - J2000_JD) * _DAY
        if scale != "utc":
            return cls.from_seconds(seconds, scale)
        whole = math.floor(seconds / _DAY + 0.5)
        day = date.fromordinal(date(2000, 1, 1).toordinal() + whole)
        of_day = seconds + 0.5 * _DAY - whole * _DAY
        return cls.from_seconds(whole * _DAY - 0.5 * _DAY + of_day + leap_seconds(day), "tai")

    # --- Reading out --------------------------------------------------------------

    def seconds(self, scale: Scale = "tdb") -> float:
        """Seconds past 2000-01-01 12:00:00 of a scale; the inverse of :meth:`from_seconds`."""
        if scale == "tdb":
            return self.tdb
        tt = _tt_from_tdb(self.tdb)
        if scale == "tt":
            return tt
        tai = tt - TT_MINUS_TAI
        if scale == "tai":
            return tai
        if scale == "utc":
            return tai - 32.0
        raise ValueError(f"scale must be 'tdb', 'tt', 'tai' or 'utc', got {scale!r}")

    def jd(self, scale: Scale = "tdb") -> float:
        """Julian date in a scale. In UTC every day is counted as 86,400 s long."""
        if scale != "utc":
            return J2000_JD + self.seconds(scale) / _DAY
        year, month, day, hour, minute, second = self.calendar("utc")
        days = _days_from_j2000(date(year, month, day))
        return J2000_JD + days - 0.5 + (3600.0 * hour + 60.0 * minute + second) / _DAY

    def calendar(self, scale: Scale = "utc") -> tuple[int, int, int, int, int, float]:
        """Calendar date and time of day in a scale.

        Returns
        -------
        tuple
            ``(year, month, day, hour, minute, second)``. In UTC the second
            runs to just under 61 during a leap second.
        """
        if scale != "utc":
            since_midnight = self.seconds(scale) + 0.5 * _DAY
            whole = math.floor(since_midnight / _DAY)
            of_day = since_midnight - whole * _DAY
        else:
            # TAI seconds since 2000-01-01 00:00:00 on the TAI clock. UTC day d
            # begins when that clock reads d days plus that day's offset.
            tai = self.seconds("tai") + 0.5 * _DAY
            whole = math.floor((tai - 37.0) / _DAY)
            while tai < _utc_day_start(whole):
                whole -= 1
            while tai >= _utc_day_start(whole + 1):
                whole += 1
            of_day = tai - _utc_day_start(whole)
        day = date.fromordinal(date(2000, 1, 1).toordinal() + whole)
        # A day with a leap second has 86,401 s; the last minute holds 61.
        in_minutes = min(of_day, _DAY - 1.0)
        hour = min(int(in_minutes // 3600.0), 23)
        minute = min(int((in_minutes - 3600.0 * hour) // 60.0), 59)
        second = of_day - 3600.0 * hour - 60.0 * minute
        return day.year, day.month, day.day, hour, minute, second

    def utc(self, digits: int = 3) -> str:
        """UTC date and time in ISO 8601 form, ``YYYY-MM-DDTHH:MM:SS.fff``.

        Parameters
        ----------
        digits : int
            Decimal places of the seconds, 0 to 6.
        """
        return self.iso("utc", digits)

    def iso(self, scale: Scale = "utc", digits: int = 3) -> str:
        """Date and time in a scale, in ISO 8601 form without a zone suffix."""
        if not 0 <= digits <= 6:
            raise ValueError("digits must be between 0 and 6")
        step = 10.0**-digits
        year, month, day, hour, minute, second = self.calendar(scale)
        if round(second / step) * step >= self._minute_length(scale):
            # Rounding would show second 60 (or 61): show the next minute instead.
            later = self + (self._minute_length(scale) - second) + 0.5 * step
            year, month, day, hour, minute, second = later.calendar(scale)
            second = math.floor(second / step) * step
        width = 2 if digits == 0 else digits + 3
        return (
            f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:0{width}.{digits}f}"
        )

    def _minute_length(self, scale: Scale) -> float:
        """Seconds in the minute this epoch falls in: 61 during a leap second's minute."""
        if scale != "utc":
            return 60.0
        year, month, day, hour, minute, _ = self.calendar("utc")
        if hour != 23 or minute != 59:
            return 60.0
        today = date(year, month, day)
        tomorrow = date.fromordinal(today.toordinal() + 1)
        return 61.0 if leap_seconds(tomorrow) > leap_seconds(today) else 60.0

    # --- Arithmetic ---------------------------------------------------------------

    def __add__(self, seconds: float) -> Epoch:
        """Return the epoch this many seconds later."""
        return Epoch(self.tdb + float(seconds))

    @overload
    def __sub__(self, other: Epoch) -> float: ...

    @overload
    def __sub__(self, other: float) -> Epoch: ...

    def __sub__(self, other: Epoch | float) -> Epoch | float:
        """Seconds from another epoch to this one, or the epoch this many seconds earlier."""
        if isinstance(other, Epoch):
            return self.tdb - other.tdb
        return Epoch(self.tdb - float(other))

    def __str__(self) -> str:
        return self.utc() + " UTC"
