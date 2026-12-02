"""Time scales and epochs: known values, round trips, leap seconds and SPICE."""

import math
from datetime import date

import pytest

from orbitect.core.time import J2000_JD, LEAP_SECONDS, Epoch, leap_seconds, tdb_minus_tt

# Dates that cover every regime: before and after the last leap seconds, both
# inside leap seconds, the J2000 epoch itself and a far-future date.
UTC_SAMPLES = [
    "1972-01-01T00:00:00",
    "1972-06-30T23:59:60.2",
    "1985-03-04T05:06:07.89",
    "1999-12-31T23:59:59.5",
    "2000-01-01T11:58:55.816",
    "2016-12-31T23:59:59.5",
    "2016-12-31T23:59:60.5",
    "2017-01-01T00:00:00",
    "2026-12-01T00:00:00",
    "2031-07-04T18:30:15.25",
]


def test_the_j2000_epoch_in_every_scale() -> None:
    # 2000-01-01 12:00:00 TT is 11:59:27.816 TAI and 11:58:55.816 UTC.
    j2000 = Epoch.from_calendar(2000, 1, 1, 12, 0, 0.0, scale="tt")
    assert j2000.seconds("tt") == pytest.approx(0.0, abs=1e-9)
    assert j2000.seconds("tai") == pytest.approx(-32.184, abs=1e-9)
    assert j2000.seconds("utc") == pytest.approx(-64.184, abs=1e-9)
    assert j2000.iso("tai") == "2000-01-01T11:59:27.816"
    assert j2000.utc() == "2000-01-01T11:58:55.816"
    assert j2000.jd("tt") == pytest.approx(J2000_JD, abs=1e-12)
    # TDB is 73 microseconds behind TT at that moment.
    assert j2000.tdb == pytest.approx(-7.2737e-5, abs=1e-8)
    assert Epoch(0.0).iso("tdb") == "2000-01-01T12:00:00.000"


def test_scale_offsets() -> None:
    epoch = Epoch.from_utc("2026-12-01T00:00:00")
    # 37 leap seconds since 2017, and TT is 32.184 s ahead of TAI by definition.
    assert epoch.seconds("tai") - epoch.seconds("utc") == pytest.approx(32.0, abs=1e-9)
    assert epoch.iso("tai") == "2026-12-01T00:00:37.000"
    assert epoch.iso("tt") == "2026-12-01T00:01:09.184"
    assert epoch.seconds("tt") - epoch.seconds("tai") == pytest.approx(32.184, abs=1e-7)
    assert epoch.tdb - epoch.seconds("tt") == pytest.approx(tdb_minus_tt(epoch.tdb), abs=2e-7)
    assert epoch.jd("utc") == 2461375.5
    assert str(epoch) == "2026-12-01T00:00:00.000 UTC"


def test_tdb_minus_tt_is_a_small_yearly_term() -> None:
    year = 365.25 * 86400.0
    values = [tdb_minus_tt(k * year / 400.0) for k in range(400)]
    assert max(values) == pytest.approx(1.657e-3, rel=1e-3)
    assert min(values) == pytest.approx(-1.657e-3, rel=1e-3)
    # It repeats with the Earth's year: the mean anomaly's period.
    period = 2.0 * math.pi / 1.99096871e-7
    assert period / 86400.0 == pytest.approx(365.26, abs=0.01)
    assert tdb_minus_tt(1e8 + period) == pytest.approx(tdb_minus_tt(1e8), abs=1e-12)


@pytest.mark.parametrize("text", UTC_SAMPLES)
def test_utc_round_trips(text: str) -> None:
    epoch = Epoch.from_utc(text)
    shown = epoch.utc(3)
    date_part, time_part = text.split("T")
    seconds = float(time_part.split(":")[2])
    assert shown.startswith(f"{date_part}T{time_part[:6]}")
    assert float(shown.split(":")[2]) == pytest.approx(seconds, abs=1e-3)
    assert Epoch.from_utc(shown).tdb == pytest.approx(epoch.tdb, abs=2e-6)
    for scale in ("tdb", "tt", "tai", "utc"):
        back = Epoch.from_seconds(epoch.seconds(scale), scale)
        assert back.tdb == pytest.approx(epoch.tdb, abs=2e-7)
        year, month, day, hour, minute, second = epoch.calendar(scale)
        if scale != "utc" or second < 60.0:
            # A UTC Julian date cannot name a moment inside a leap second.
            assert Epoch.from_jd(epoch.jd(scale), scale).tdb == pytest.approx(epoch.tdb, abs=1e-4)
            again = Epoch.from_calendar(year, month, day, hour, minute, second, scale)
            assert again.tdb == pytest.approx(epoch.tdb, abs=2e-6)


def test_a_leap_second_is_a_real_second() -> None:
    before = Epoch.from_utc("2016-12-31T23:59:59")
    inside = Epoch.from_utc("2016-12-31T23:59:60")
    after = Epoch.from_utc("2017-01-01T00:00:00")
    assert inside - before == pytest.approx(1.0, abs=1e-6)
    assert after - before == pytest.approx(2.0, abs=1e-6)

    def elapsed(a: str, b: str) -> float:
        """SI seconds on the Earth between two UTC moments."""
        return Epoch.from_utc(b).seconds("tai") - Epoch.from_utc(a).seconds("tai")

    assert inside.utc() == "2016-12-31T23:59:60.000"
    assert inside.calendar()[3:5] == (23, 59)
    # A day with a leap second is 86,401 s long.
    assert elapsed("2016-12-31", "2017-01-01") == pytest.approx(86401.0, abs=1e-6)
    assert elapsed("2017-12-31", "2018-01-01") == pytest.approx(86400.0, abs=1e-6)
    # Counted in TDB the same day is 29 microseconds longer: the two clocks
    # drift apart and back over the year.
    day = Epoch.from_utc("2017-01-01") - Epoch.from_utc("2016-12-31")
    assert day - 86401.0 == pytest.approx(2.9e-5, abs=2e-6)
    # Second 60 exists only then.
    with pytest.raises(ValueError, match="leap second"):
        Epoch.from_utc("2017-06-30T23:59:60")
    with pytest.raises(ValueError, match="leap second"):
        Epoch.from_utc("2016-12-31T12:00:60")
    with pytest.raises(ValueError, match="below 60"):
        Epoch.from_calendar(2016, 12, 31, 23, 59, 60.0, scale="tt")


def test_leap_second_table() -> None:
    assert leap_seconds(date(1972, 1, 1)) == 10.0
    assert leap_seconds(date(2016, 12, 31)) == 36.0
    assert leap_seconds(date(2017, 1, 1)) == 37.0
    assert leap_seconds(date(2030, 1, 1)) == 37.0
    assert [offset for _, offset in LEAP_SECONDS] == [float(v) for v in range(10, 38)]
    with pytest.raises(ValueError, match="1972"):
        leap_seconds(date(1971, 12, 31))
    with pytest.raises(ValueError, match="1972"):
        Epoch.from_utc("1969-07-20T20:17:40")


def test_rounding_for_display_carries_into_the_next_minute() -> None:
    assert Epoch.from_utc("1999-12-31T23:59:59.9996").utc(3) == "2000-01-01T00:00:00.000"
    assert Epoch.from_utc("1999-12-31T23:59:59.9996").utc(6) == "1999-12-31T23:59:59.999600"
    assert Epoch.from_utc("2026-03-05T10:20:59.6").utc(0) == "2026-03-05T10:21:00"
    # In the minute that holds a leap second, 59.6 rounds to second 60.
    assert Epoch.from_utc("2016-12-31T23:59:59.6").utc(0) == "2016-12-31T23:59:60"
    assert Epoch.from_utc("2016-12-31T23:59:60.9999").utc(3) == "2017-01-01T00:00:00.000"
    with pytest.raises(ValueError, match="digits"):
        Epoch(0.0).utc(7)


def test_arithmetic_and_ordering() -> None:
    start = Epoch.from_utc("2026-12-01T00:00:00")
    later = start + 3600.0
    assert later - start == 3600.0
    assert (later - 3600.0) == start
    assert start < later and max(start, later) is later
    assert later.utc() == "2026-12-01T01:00:00.000"


@pytest.mark.parametrize(
    "text",
    ["yesterday", "2026-13-01", "2026-12-01T25:00:00", "2026-12-01T00:00:00+02:00", "2026-12"],
)
def test_unreadable_dates_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        Epoch.from_utc(text)


def test_other_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        Epoch(math.nan)
    with pytest.raises(ValueError, match="scale"):
        Epoch.from_seconds(0.0, "gps")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scale"):
        Epoch(0.0).seconds("gps")  # type: ignore[arg-type]
    assert Epoch.from_utc(" 2026-12-01 06:30Z ").utc(0) == "2026-12-01T06:30:00"


@pytest.mark.network
@pytest.mark.parametrize("text", UTC_SAMPLES)
def test_matches_spice(text: str) -> None:
    # SPICE's ET is TDB seconds past J2000, from the same formula and the
    # leap-second kernel. Needs the optional ephemeris extra.
    spiceypy = pytest.importorskip("spiceypy")
    kernels = pytest.importorskip("naif_leapseconds")
    spiceypy.kclear()
    spiceypy.furnsh(kernels.leapseconds)
    try:
        epoch = Epoch.from_utc(text)
        assert epoch.tdb == pytest.approx(spiceypy.str2et(text), abs=2e-7)
        assert spiceypy.et2utc(epoch.tdb, "ISOC", 3) == epoch.utc(3)
        assert spiceypy.unitim(epoch.tdb, "ET", "TDT") == pytest.approx(
            epoch.seconds("tt"), abs=2e-7
        )
        assert spiceypy.unitim(epoch.tdb, "ET", "TAI") == pytest.approx(
            epoch.seconds("tai"), abs=2e-7
        )
        assert spiceypy.unitim(epoch.tdb, "ET", "JDTDB") == pytest.approx(
            epoch.jd("tdb"), abs=1e-9
        )
    finally:
        spiceypy.kclear()
