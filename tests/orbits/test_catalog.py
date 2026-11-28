import numpy as np
import pytest

from orbitect.core.frames import Frame
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import (
    VALIDATION_ORBITS,
    jpl_lagrange_points,
    list_orbits,
    load_orbit,
    validation_orbits,
)

from tolerances import EPS

NAMES = [
    "halo_l2_southern",
    "low_prograde_eastern",
    "distant_retrograde",
    "butterfly_northern",
    "lyapunov_l1",
    "long_period_l4",
    "resonant_3_1",
]

# Periods in days as listed in the MOONSET thesis, Table 2.1 (4 decimals).
THESIS_PERIOD_DAYS = dict(
    zip(NAMES, [6.4328, 5.9581, 14.5170, 16.5185, 28.9253, 93.3954, 28.8165], strict=True)
)


def test_validation_set_is_the_seven_thesis_orbits() -> None:
    assert sorted(validation_orbits()) == sorted(NAMES) == sorted(VALIDATION_ORBITS)


def test_every_listed_orbit_loads_with_a_description() -> None:
    listing = list_orbits()
    assert set(NAMES) < set(listing)
    assert {"nrho_9_2_l2_southern", "nrho_4_1_l2_southern"} <= set(listing)
    for name, description in listing.items():
        orbit = load_orbit(name)
        # Plain-language sentence a non-specialist can read.
        assert description == orbit.description
        assert 30 < len(description) < 250
        assert description.endswith(".")
        assert orbit.name == name
        assert orbit.system is EARTH_MOON
        assert orbit.x0.shape == (6,)
        assert np.all(np.isfinite(orbit.x0))
        assert orbit.period > 0
        assert orbit.stability >= 1.0


@pytest.mark.parametrize("name", NAMES)
def test_periods_match_thesis_table(name: str) -> None:
    np.testing.assert_allclose(
        load_orbit(name).period_days, THESIS_PERIOD_DAYS[name], rtol=0, atol=5e-5
    )


def test_halo_matches_thesis_appendix_values() -> None:
    halo = load_orbit("halo_l2_southern")
    assert halo.family == "halo"
    np.testing.assert_allclose(halo.jacobi, 3.051240, rtol=1e-6)
    np.testing.assert_allclose(halo.stability, 1.189603, rtol=1e-6)
    np.testing.assert_allclose(halo.state.r_km[[0, 2]], [3.965212e5, -6.967025e4], rtol=1e-6)


def test_orbit_state_is_tagged_and_read_only() -> None:
    orbit = load_orbit("distant_retrograde")
    assert orbit.state.frame is Frame.ROTATING
    assert orbit.state.t == 0.0
    with pytest.raises(ValueError):
        orbit.x0[0] = 0.0
    # The returned dicts are copies; changing them does not affect the catalog.
    validation_orbits().clear()
    list_orbits().clear()
    assert len(validation_orbits()) == 7
    assert len(list_orbits()) >= 9


def test_unknown_orbit_lists_the_choices() -> None:
    with pytest.raises(KeyError, match="halo_l2_southern"):
        load_orbit("nope")


def test_lagrange_points_match_jpl() -> None:
    # JPL publishes 15 significant digits.
    ours = CR3BP(EARTH_MOON.mu).lagrange_points()
    np.testing.assert_allclose(ours, jpl_lagrange_points(), rtol=0, atol=64 * EPS)


def test_nrho_presets_have_the_intended_periods() -> None:
    # 9:2 and 4:1 with the 29.530588-day synodic month; the catalog is discrete, so
    # the closest member is within 0.05 percent.
    np.testing.assert_allclose(
        load_orbit("nrho_9_2_l2_southern").period_days, 29.530588 * 2 / 9, rtol=5e-4
    )
    np.testing.assert_allclose(
        load_orbit("nrho_4_1_l2_southern").period_days, 29.530588 / 4, rtol=5e-4
    )
