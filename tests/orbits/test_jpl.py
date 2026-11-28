import json
import os
from pathlib import Path

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.orbits import jpl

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
