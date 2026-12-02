import json
import os
from pathlib import Path

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits import jpl
from orbitect.propagate import propagate
from orbitect.verify import propagation as vp

SAMPLE = json.loads((Path(__file__).parent / "data" / "halo_l2_s_sample.json").read_text())


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ORBITECT_CACHE", str(tmp_path))
    return tmp_path


def test_parse_family_reads_system_and_orbits() -> None:
    family = jpl.parse_family(SAMPLE)
    assert family.family == "halo"
    assert family.libration_point == 2
    assert family.branch == "S"
    assert len(family) == 6
    assert family.x0.shape == (6, 6)
    assert family.system == EARTH_MOON
    np.testing.assert_allclose(
        family.period_days, family.period * EARTH_MOON.TU_s / 86400, rtol=4e-16 * 4
    )


def test_members_are_periodic_orbits() -> None:
    family = jpl.parse_family(SAMPLE)
    orbit = family[2]
    assert orbit.family == "halo"
    assert orbit.name == "halo_2_S_2"
    assert orbit.period == family.period[2]
    np.testing.assert_array_equal(orbit.x0, family.x0[2])
    assert family[-1].name == "halo_2_S_5"
    with pytest.raises(IndexError):
        family[6]


def test_closest_picks_by_any_criterion() -> None:
    family = jpl.parse_family(SAMPLE)
    for i in range(len(family)):
        assert family.closest(period_days=family.period_days[i] * 1.0001).name == family[i].name
        assert family.closest(jacobi=family.jacobi[i] + 1e-7).name == family[i].name
    both = family.closest(period_days=family.period_days[3], stability=family.stability[3])
    assert both.name == family[3].name
    with pytest.raises(ValueError, match="at least one"):
        family.closest()


def test_fetch_downloads_once_then_uses_cache(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def fake_download(url: str, timeout: float) -> dict:
        calls.append(url)
        return SAMPLE

    monkeypatch.setattr(jpl, "_download", fake_download)
    first = jpl.fetch_family("halo", libration_point=2, branch="S")
    second = jpl.fetch_family("halo", libration_point=2, branch="S")
    assert len(calls) == 1
    assert "sys=earth-moon" in calls[0]
    assert "family=halo" in calls[0]
    assert "libr=2" in calls[0]
    assert "branch=S" in calls[0]
    np.testing.assert_array_equal(first.x0, second.x0)
    assert len(list(cache.glob("earth-moon_halo_*.json"))) == 1

    jpl.fetch_family("halo", libration_point=2, branch="S", use_cache=False)
    assert len(calls) == 2
    # A different request does not reuse the file.
    jpl.fetch_family("halo", libration_point=1, branch="S")
    assert len(calls) == 3


def test_unknown_family_is_rejected_before_any_request(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jpl, "_download", lambda url, timeout: pytest.fail("should not download"))
    with pytest.raises(ValueError, match="choose from"):
        jpl.fetch_family("spirograph")


def test_empty_or_error_reply_raises(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jpl, "_download", lambda url, timeout: {"message": "bad branch"})
    with pytest.raises(jpl.CatalogError, match="bad branch"):
        jpl.fetch_family("halo", libration_point=2, branch="Q")
    assert not list(cache.glob("*.json"))


def test_unreachable_host_raises_catalog_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jpl, "API_URL", "http://127.0.0.1:9/none")
    with pytest.raises(jpl.CatalogError, match="could not reach"):
        jpl.fetch_family("dro", use_cache=False, timeout=2.0)


def test_cache_dir_default_and_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ORBITECT_CACHE", raising=False)
    assert jpl.cache_dir() == Path.home() / ".cache" / "orbitect"
    monkeypatch.setenv("ORBITECT_CACHE", str(tmp_path))
    assert jpl.cache_dir() == tmp_path


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("ORBITECT_NETWORK_TESTS"), reason="needs JPL access")
def test_live_catalog_matches_shipped_orbit(cache: Path) -> None:
    from orbitect.orbits.catalog import load_orbit

    shipped = load_orbit("halo_l2_southern")
    family = jpl.fetch_family("halo", libration_point=2, branch="S")
    live = family.closest(period_days=shipped.period_days, jacobi=shipped.jacobi)
    np.testing.assert_array_equal(live.x0, shipped.x0)
    with pytest.raises(jpl.CatalogError, match="rejected"):
        jpl.fetch_family("halo", system="earth-moon", libration_point=9, branch="S")


# --- Shipped samples of every family ---------------------------------------------

SHIPPED = jpl.list_families()


def _label(key: tuple[str, int | None, str | None]) -> str:
    return "-".join(str(part) for part in key if part is not None)


def test_every_catalog_family_is_shipped() -> None:
    assert len(SHIPPED) == 42
    assert {family for family, _, _ in SHIPPED} == set(jpl.FAMILIES)
    for family, point, branch in SHIPPED:
        sample = jpl.sample_family(family, libration_point=point, branch=branch)
        assert sample.system == EARTH_MOON
        assert (sample.family, sample.libration_point, sample.branch) == (family, point, branch)
        assert len(sample) >= 8
        assert sample.x0.shape == (len(sample), 6)
        # The catalog lists a family by rising Jacobi constant, and the sample keeps
        # that order.
        assert np.all(np.diff(sample.jacobi) >= 0.0)


def test_northern_and_southern_branches_mirror_each_other() -> None:
    mirror = np.array([1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
    for family, point in (("halo", 1), ("halo", 2), ("halo", 3), ("butterfly", None)):
        north = jpl.sample_family(family, libration_point=point, branch="N")
        south = jpl.sample_family(family, libration_point=point, branch="S")
        # Two southern branches carry more members, for the tests that follow them.
        # The first and last members of a family are always kept.
        ends = [0, -1]
        np.testing.assert_array_equal(north.x0[ends] * mirror, south.x0[ends])
        np.testing.assert_array_equal(north.period[ends], south.period[ends])
        if len(north) == len(south):
            np.testing.assert_array_equal(north.x0 * mirror, south.x0)


def test_sample_family_names_the_choices_when_there_is_no_match() -> None:
    with pytest.raises(KeyError, match="unknown family 'spiral'"):
        jpl.sample_family("spiral")
    with pytest.raises(KeyError, match=r"shipped \(libration_point, branch\) pairs"):
        jpl.sample_family("halo", libration_point=4, branch="S")


@pytest.mark.parametrize("key", SHIPPED, ids=_label)
def test_shipped_members_reproduce_the_catalog(key: tuple[str, int | None, str | None]) -> None:
    model = CR3BP(EARTH_MOON.mu)
    sample = jpl.sample_family(key[0], libration_point=key[1], branch=key[2])
    # JPL publishes 15 significant digits of the Jacobi constant; measured worst
    # case 1.0e-14 (a distant retrograde orbit with a constant of 4.6).
    assert np.abs(model.jacobi_constant(sample.x0) - sample.jacobi).max() < 3e-14
    for i in range(len(sample)):
        flown = propagate(model, sample.x0[i], (0.0, sample.period[i]), stm=True)
        assert flown.stm is not None
        # Measured worst case 4.6e-7, on the largest L2 Lyapunov orbit, which
        # multiplies an error by 727 each revolution. Most close to 1e-9.
        assert np.abs(flown.x[-1] - sample.x0[i]).max() < 5e-6
        # Measured worst case 7e-3, on orbits that pass close to a body, where the
        # last published digit of the state matters. Most match to 1e-8.
        index = vp.stability_index(flown.stm[-1])
        np.testing.assert_allclose(index, sample.stability[i], rtol=3e-2)


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("ORBITECT_NETWORK_TESTS"), reason="needs JPL access")
@pytest.mark.parametrize(
    "key", [("halo", 2, "S"), ("butterfly", None, "S"), ("dro", None, None), ("lyapunov", 1, None)]
)
def test_shipped_members_are_the_live_catalog_members(
    cache: Path, key: tuple[str, int | None, str | None]
) -> None:
    from importlib import resources

    text = resources.files("orbitect.orbits.data").joinpath("jpl_families.json").read_text()
    entry = next(
        e
        for e in json.loads(text)["families"]
        if (e["family"], e["libration_point"], e["branch"]) == key
    )
    live = jpl.fetch_family(key[0], libration_point=key[1], branch=key[2])
    shipped = jpl.sample_family(key[0], libration_point=key[1], branch=key[2])
    assert len(live) == entry["catalog_size"]
    np.testing.assert_array_equal(live.x0[entry["index"]], shipped.x0)
    np.testing.assert_array_equal(live.period[entry["index"]], shipped.period)


def test_members_in_order_along_the_family() -> None:
    # The southern L2 halos' Jacobi constant falls and rises again along the
    # family, so the catalog's order jumps between its two stretches. In order
    # along the family the path through the members is 14 times shorter, and
    # the distance along it is a slider position.
    by_jacobi = jpl.sample_family("halo", libration_point=2, branch="S")
    along = jpl.sample_family("halo", libration_point=2, branch="S", order="along")
    assert np.all(np.diff(by_jacobi.jacobi) >= 0.0)
    assert not np.all(np.diff(along.jacobi) >= 0.0)
    assert along.arclength[0] == 0.0 and np.all(np.diff(along.arclength) > 0.0)
    assert along.arclength[-1] < by_jacobi.arclength[-1] / 10.0
    # The same orbits, each with its own period, Jacobi constant and stability.
    assert len(along) == len(by_jacobi)
    for k in (0, 7, len(along) - 1):
        match = int(np.argmin(np.abs(by_jacobi.jacobi - along.jacobi[k])))
        np.testing.assert_array_equal(along.x0[k], by_jacobi.x0[match])
        assert along.period[k] == by_jacobi.period[match]
        assert along.stability[k] == by_jacobi.stability[match]
    # No step along it is much longer than its neighbors: nothing was skipped.
    steps = np.diff(along.arclength)
    assert steps.max() < 6.0 * np.median(steps)
    # A family already in order is left as it is.
    lyapunov = jpl.sample_family("lyapunov", libration_point=1)
    np.testing.assert_array_equal(lyapunov.along().x0, lyapunov.x0)
    with pytest.raises(ValueError, match="order"):
        jpl.sample_family("halo", libration_point=2, branch="S", order="period")
