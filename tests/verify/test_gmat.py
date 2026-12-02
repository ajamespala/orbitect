"""The cross-check against GMAT. Needs the optional gmat and ephemeris extras."""

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.core.time import Epoch
from orbitect.orbits.catalog import load_orbit
from orbitect.verify.gmat import (
    GMAT_GM_KM3S2,
    GmatCheck,
    cross_check_gmat,
    gmat_available,
    gmat_kernels,
)

EPOCH = Epoch.from_utc("2026-12-01T00:00:00")
SCALE = np.array([EARTH_MOON.LU_km] * 3 + [EARTH_MOON.VU_kms] * 3)


def manual_check(gap_km: float) -> GmatCheck:
    ours = np.array([[1.0, 2.0, 3.0, 0.1, 0.2, 0.3], [4.0, 5.0, 6.0, 0.4, 0.5, 0.6]])
    theirs = ours + np.array([gap_km, 0.0, 0.0, 1e-6, 0.0, 0.0])
    return GmatCheck(np.array([10.0, 30.0]), ours, theirs, 1.0)


def test_the_report_without_gmat() -> None:
    close, far = manual_check(0.002), manual_check(3.0)
    assert close.passed and not far.passed
    assert str(close) == "PASS: Agrees with GMAT to 2 m over 30 days"
    assert str(far) == "FAIL: Differs from GMAT by 3 km"
    summary = close.summary()
    assert summary["largest_position_difference_km"] == pytest.approx(0.002)
    assert summary["final_velocity_difference_ms"] == pytest.approx(1e-3)
    assert summary["span_days"] == 30.0 and summary["tolerance_km"] == 1.0
    row = close.rows()[0]
    assert row["t_days"] == 10.0 and row["position_difference_km"] == pytest.approx(0.002)
    assert set(row) == {
        "t_days",
        "position_difference_km",
        "velocity_difference_ms",
        "position_km",
        "gmat_position_km",
    }
    assert set(GMAT_GM_KM3S2) == {"EARTH", "MOON", "SUN"}


def test_without_gmat_the_check_says_how_to_get_it() -> None:
    if gmat_available():
        pytest.skip("gmatpy is installed here")
    with pytest.raises(ImportError, match="optional cross-check"):
        cross_check_gmat(np.ones(6), EPOCH, [1.0])
    with pytest.raises(ImportError, match="optional cross-check"):
        gmat_kernels()


@pytest.fixture(scope="module")
def nrho_state_km() -> np.ndarray:
    """The 9:2 NRHO's apolune laid into the real Earth-Moon frame at the epoch."""
    pytest.importorskip("gmatpy")
    pytest.importorskip("spiceypy")
    from orbitect.models.ephemeris import EphemerisModel

    model = EphemerisModel.from_spice(EPOCH, 2.0, gm_km3s2=GMAT_GM_KM3S2, kernels=gmat_kernels())
    return model.from_rotating(load_orbit("nrho_9_2_l2_southern").x0, 0.0) * SCALE


@pytest.mark.network
def test_gate_a_propagation_matches_gmat_within_1_km_after_30_days(
    nrho_state_km: np.ndarray,
) -> None:
    # Thirty days from a near-rectilinear halo orbit's apolune: four passes
    # within a few thousand km of the Moon, each of which magnifies any
    # difference between the two propagators. Point masses for the Earth, the
    # Moon and the Sun on both sides, on the same ephemeris and constants.
    check = cross_check_gmat(nrho_state_km, EPOCH, [1.0, 5.0, 10.0, 20.0, 30.0])
    assert check.passed, str(check)
    assert check.position_difference_km[0] < 1e-5  # a centimetre after a day
    assert check.position_difference_km[-1] < 0.05  # and metres after thirty
    assert check.velocity_difference_ms[-1] < 1e-3
    assert check.summary()["span_days"] == 30.0


@pytest.mark.network
def test_the_comparison_needs_the_same_ephemeris_and_constants(nrho_state_km: np.ndarray) -> None:
    # The same check with this package's default model, on DE440 with DE440's
    # constants: both are right, and they are kilometres apart after a month.
    pytest.importorskip("naif_de440")
    from orbitect.models.ephemeris import EphemerisModel

    de440 = EphemerisModel.from_spice(EPOCH, 30.0)
    check = cross_check_gmat(nrho_state_km, EPOCH, [30.0], model=de440)
    matched = cross_check_gmat(nrho_state_km, EPOCH, [30.0])
    assert check.position_difference_km[-1] > 20.0 * matched.position_difference_km[-1]
    with pytest.raises(ValueError, match="shape"):
        cross_check_gmat(nrho_state_km[:3], EPOCH, [1.0])
    with pytest.raises(ValueError, match="increasing"):
        cross_check_gmat(nrho_state_km, EPOCH, [5.0, 1.0])
