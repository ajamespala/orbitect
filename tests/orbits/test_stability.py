"""Floquet multipliers, stability indices and modes of periodic orbits."""

import math

import numpy as np
import pytest
from scipy.linalg import block_diag, expm

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.orbits.stability import Floquet, floquet, multiplier_of, stability_indices
from orbitect.propagate import propagate
from orbitect.verify import propagation as vp

CR = CR3BP(EARTH_MOON.mu)
NAMES = sorted(list_orbits())
HALO = load_orbit("halo_l2_southern")


@pytest.fixture(scope="module")
def results() -> dict[str, Floquet]:
    return {name: floquet(CR, load_orbit(name).x0, load_orbit(name).period) for name in NAMES}


class Linear:
    """A linear system dx/dt = A x, whose flow over a time T is expm(A T)."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=float)

    @property
    def state_dim(self) -> int:
        return self.matrix.shape[0]

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return self.matrix @ x

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return self.matrix


def rotation(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def mixed(blocks: list[np.ndarray], seed: int = 0) -> np.ndarray:
    """The blocks on a diagonal, seen in a random basis."""
    core = block_diag(*blocks)
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=core.shape) + 3.0 * np.eye(core.shape[0])
    return basis @ core @ np.linalg.inv(basis)


# --- Indices from traces -----------------------------------------------------------


def test_indices_of_a_matrix_built_from_known_pairs() -> None:
    # The CR3BP's structure: a pair fixed at 1 that does not diagonalize, a real
    # pair and a pair on the unit circle.
    shear = np.array([[1.0, 0.7], [0.0, 1.0]])
    matrix = mixed([shear, np.diag([-3.0, -1.0 / 3.0]), rotation(1.1)])
    indices = stability_indices(matrix)
    assert indices.dtype == np.complex128
    # Rounding in the similarity transform, measured 2e-13.
    np.testing.assert_allclose(indices.real, [math.cos(1.1), -5.0 / 3.0], rtol=0.0, atol=1e-11)
    np.testing.assert_array_equal(indices.imag, 0.0)


def test_indices_stay_exact_where_two_pairs_meet_at_one() -> None:
    # Four multipliers at 1 in two blocks that do not diagonalize: the situation at
    # a branch point. Eigenvalues of such a matrix scatter by about 1e-8; the
    # traces give the index to rounding.
    shear = np.array([[1.0, 0.7], [0.0, 1.0]])
    matrix = mixed([shear, shear.T, rotation(0.4)])
    np.testing.assert_allclose(
        stability_indices(matrix).real, [1.0, math.cos(0.4)], rtol=0.0, atol=1e-11
    )
    scatter = np.abs(np.linalg.eigvals(matrix) - 1.0)
    assert np.sort(scatter)[3] > 1e-10


def test_complex_pair_of_indices() -> None:
    # Four multipliers r e^(+-i a), e^(+-i a) / r: off the real axis and the circle.
    r, a = 1.5, 0.8
    lam = r * complex(math.cos(a), math.sin(a))
    blocks = [np.eye(2), r * rotation(a), rotation(a) / r]
    indices = stability_indices(mixed(blocks))
    expected = 0.5 * (lam + 1.0 / lam)
    np.testing.assert_allclose(indices, [expected, expected.conjugate()], rtol=1e-11)


@pytest.mark.parametrize(
    ("blocks", "trivial", "expected"),
    [
        ([np.diag([4.0, 0.25])], 0, [2.125]),
        ([np.eye(2), rotation(2.0)], 1, [math.cos(2.0)]),
        ([np.eye(2), rotation(2.0)], 0, [1.0, math.cos(2.0)]),
        (
            [np.diag([2.0, 0.5]), rotation(0.3), rotation(2.5)],
            0,
            [1.25, math.cos(0.3), math.cos(2.5)],
        ),
        ([np.eye(2), np.eye(2), np.diag([-2.0, -0.5])], 2, [-1.25]),
        (
            [np.eye(2), np.diag([2.0, 0.5]), rotation(0.3), rotation(2.5)],
            1,
            [1.25, math.cos(0.3), math.cos(2.5)],
        ),
    ],
)
def test_indices_for_other_sizes_and_trivial_pairs(
    blocks: list[np.ndarray], trivial: int, expected: list[float]
) -> None:
    indices = stability_indices(mixed(blocks, seed=3), trivial=trivial)
    # Measured worst case 3e-12, on the cubic of the three-index cases.
    np.testing.assert_allclose(indices.real, expected, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(indices.imag, 0.0, atol=1e-10)


def test_indices_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="even size"):
        stability_indices(np.eye(3))
    with pytest.raises(ValueError, match="even size"):
        stability_indices(np.ones((4, 6)))
    with pytest.raises(ValueError, match="trivial"):
        stability_indices(np.eye(4), trivial=3)
    with pytest.raises(ValueError, match="at most three"):
        stability_indices(np.eye(8), trivial=0)
    assert stability_indices(np.eye(2), trivial=1).size == 0


def test_multiplier_of_an_index() -> None:
    assert multiplier_of(2.0) == pytest.approx(2.0 + math.sqrt(3.0), rel=1e-15)
    assert multiplier_of(-2.0) == pytest.approx(-2.0 - math.sqrt(3.0), rel=1e-15)
    on_circle = multiplier_of(0.5)
    assert on_circle == pytest.approx(complex(0.5, math.sqrt(0.75)), rel=1e-15)
    assert multiplier_of(1.0) == 1.0
    assert multiplier_of(-1.0) == -1.0


# --- The CR3BP's structure, on real orbits -------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_indices_agree_with_the_eigenvalues(name: str, results: dict[str, Floquet]) -> None:
    result = results[name]
    values = np.linalg.eigvals(result.monodromy)
    # Drop the pair at 1 and pair up the rest through lambda + 1/lambda.
    rest = values[np.argsort(np.abs(values - 1.0))[2:]]
    from_eigenvalues = np.sort(np.unique(np.round((0.5 * (rest + 1.0 / rest)).real, 6)))[::-1]
    # None of these orbits is at a branch point, so eigenvalues are good to six
    # digits of an index. The largest index here is 53.67.
    np.testing.assert_allclose(result.indices.real, from_eigenvalues, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("name", NAMES)
def test_unsigned_index_matches_the_catalog(name: str, results: dict[str, Floquet]) -> None:
    # The same check as the Phase 1 gate, through the trace formula. Measured worst
    # case 1.4e-9 relative (the 3:1 resonant orbit).
    np.testing.assert_allclose(
        results[name].stability_index, load_orbit(name).stability, rtol=1e-7
    )
    assert results[name].stability_index == pytest.approx(
        vp.stability_index(results[name].monodromy), rel=1e-6
    )


def test_monodromy_has_the_structure_the_theory_requires() -> None:
    matrix = floquet(CR, HALO.x0, HALO.period, directions=False).monodromy
    # Volume is preserved. Measured 6e-13.
    assert abs(np.linalg.det(matrix) - 1.0) < 1e-10
    # A shift along the orbit stays a shift along the orbit. Measured 3e-11: the
    # catalog state closes to 1e-11 and the matrix has entries of a few hundred.
    flow = CR.rhs(0.0, HALO.x0)
    np.testing.assert_allclose(matrix @ flow, flow, rtol=0.0, atol=1e-9)
    # The Jacobi constant of a neighbor is kept, so its gradient is a left
    # eigenvector with eigenvalue 1. The gradient is taken by central differences.
    step = 1e-6
    gradient = np.array(
        [
            (CR.jacobi_constant(HALO.x0 + step * e) - CR.jacobi_constant(HALO.x0 - step * e))
            / (2.0 * step)
            for e in np.eye(6)
        ]
    )
    np.testing.assert_allclose(gradient @ matrix, gradient, rtol=0.0, atol=1e-8)


def test_kinds_of_the_shipped_orbits(results: dict[str, Floquet]) -> None:
    kinds = {name: tuple(mode.kind for mode in result.modes) for name, result in results.items()}
    # The reference halo and both near-rectilinear orbits grow by switching sides.
    for name in ("halo_l2_southern", "nrho_9_2_l2_southern", "nrho_4_1_l2_southern"):
        assert kinds[name] == ("center", "flip_saddle")
    # The large L1 Lyapunov orbit grows both ways at once.
    assert kinds["lyapunov_l1"] == ("saddle", "flip_saddle")
    assert kinds["resonant_3_1"] == ("saddle", "center")
    stable = {name for name, result in results.items() if result.stable}
    assert stable == {
        "butterfly_northern",
        "distant_retrograde",
        "long_period_l4",
        "low_prograde_eastern",
    }


def test_the_reference_halo_multiplies_a_deviation_by_minus_1_834() -> None:
    result = floquet(CR, HALO.x0, HALO.period)
    mode = result.dominant
    assert mode.kind == "flip_saddle"
    assert mode.index.real == pytest.approx(-HALO.stability, rel=1e-9)
    assert mode.multiplier.real == pytest.approx(-1.833928, rel=1e-6)
    assert mode.label == "grows, switching sides on every revolution"
    # 6.43 days per revolution and a growth of 1.834: tenfold in 24.4 days.
    assert result.tenfold_days == pytest.approx(24.42, abs=0.01)
    assert result.efold_days == pytest.approx(result.tenfold_days / math.log(10.0))

    # Fly it: a small step along the growing direction comes back 1.834 times
    # larger and on the other side, with no use of the state transition matrix.
    assert mode.unstable is not None and mode.stable is not None
    size = 1e-7
    base = propagate(CR, HALO.x0, (0.0, HALO.period)).x[-1]
    grown = propagate(CR, HALO.x0 + size * mode.unstable, (0.0, HALO.period)).x[-1]
    # Second-order terms are of relative size 1e-5 at this step.
    np.testing.assert_allclose(
        (grown - base) / size, mode.multiplier.real * mode.unstable, atol=2e-4
    )
    shrunk = propagate(CR, HALO.x0 + size * mode.stable, (0.0, HALO.period)).x[-1]
    np.testing.assert_allclose(
        (shrunk - base) / size, mode.stable / mode.multiplier.real, atol=2e-4
    )


@pytest.mark.parametrize("name", NAMES)
def test_directions_are_eigenvectors(name: str, results: dict[str, Floquet]) -> None:
    orbit = load_orbit(name)
    result = results[name]
    backward = vp.monodromy(CR, orbit.x0, -orbit.period)
    mirror = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    for mode in result.modes:
        if mode.kind == "center":
            assert mode.unstable is None and mode.stable is None
            assert mode.efold_time == math.inf
            continue
        assert mode.unstable is not None and mode.stable is not None
        lam = mode.multiplier.real
        for vector in (mode.unstable, mode.stable):
            assert np.linalg.norm(vector) == pytest.approx(1.0, rel=1e-14)
            assert vector[np.argmax(np.abs(vector[:3]))] > 0.0
        # Each is the fastest-growing direction of its own map. Measured worst case
        # 5e-9 (the L1 Lyapunov orbit, which grows 107 times a revolution).
        forward_miss = result.monodromy @ mode.unstable - lam * mode.unstable
        backward_miss = backward @ mode.stable - lam * mode.stable
        assert np.abs(forward_miss).max() < 1e-7 * abs(lam)
        assert np.abs(backward_miss).max() < 1e-7 * abs(lam)
        assert mode.efold_time == pytest.approx(orbit.period / math.log(abs(lam)))
        # These orbits start on the x-z plane moving straight across it, so
        # running time backward mirrors them in that plane, and the decaying
        # direction is the mirror image of the growing one. Measured 2e-10.
        if abs(orbit.x0[1]) < 1e-12 and abs(orbit.x0[3]) < 1e-9 and abs(orbit.x0[5]) < 1e-9:
            mirrored = mirror * mode.unstable
            assert abs(abs(mirrored @ mode.stable) - 1.0) < 1e-7


def test_directions_can_be_skipped() -> None:
    result = floquet(CR, HALO.x0, HALO.period, directions=False)
    assert result.dominant.unstable is None
    assert result.dominant.stable is None
    assert result.dominant.kind == "flip_saddle"


# --- A system with a closed-form answer --------------------------------------------


def test_linear_saddle_and_center_have_the_exact_multipliers() -> None:
    # dx/dt = A x with a saddle of rate 0.3 in one plane and a rotation of rate 2
    # in another. Any time T is a period of the orbit sitting at the origin, and
    # the multipliers are e^(+-0.3 T) and e^(+-2i T).
    saddle = np.array([[0.0, 0.3], [0.3, 0.0]])
    spin = np.array([[0.0, 2.0], [-2.0, 0.0]])
    generator = mixed([saddle, spin], seed=5)
    model = Linear(generator)
    period = 4.0
    result = floquet(model, np.zeros(4), period, trivial=0)
    np.testing.assert_allclose(result.monodromy, expm(generator * period), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        result.indices.real, [math.cosh(0.3 * period), math.cos(2.0 * period)], rtol=1e-10
    )
    assert [mode.kind for mode in result.modes] == ["saddle", "center"]
    assert not result.stable
    growing = result.modes[0]
    assert growing.multiplier.real == pytest.approx(math.exp(0.3 * period), rel=1e-10)
    assert growing.efold_time == pytest.approx(1.0 / 0.3, rel=1e-10)
    assert growing.unstable is not None and growing.stable is not None
    # The growing and decaying directions are A's own eigenvectors.
    np.testing.assert_allclose(generator @ growing.unstable, 0.3 * growing.unstable, atol=1e-9)
    np.testing.assert_allclose(generator @ growing.stable, -0.3 * growing.stable, atol=1e-9)


def test_linear_spiral_is_named_as_one() -> None:
    # Eigenvalues +-0.2 +- 1.5i: growth with rotation, in a 4-state system.
    grow = np.array([[0.2, 1.5], [-1.5, 0.2]])
    result = floquet(Linear(mixed([grow, -grow.T], seed=7)), np.zeros(4), 1.0, trivial=0)
    assert [mode.kind for mode in result.modes] == ["spiral", "spiral"]
    assert result.growth == pytest.approx(math.exp(0.2), rel=1e-9)
    assert result.modes[0].index == pytest.approx(result.modes[1].index.conjugate())
    assert result.modes[0].unstable is None
    assert "grows while rotating" in str(result)
    assert result.summary()["modes"][0]["index"] is None


# --- Reporting ---------------------------------------------------------------------


def test_summary_and_text(results: dict[str, Floquet]) -> None:
    halo = results["halo_l2_southern"]
    summary = halo.summary()
    assert summary["period_days"] == pytest.approx(HALO.period_days)
    assert summary["stable"] is False
    assert summary["growth_per_revolution"] == pytest.approx(1.833928, rel=1e-6)
    assert [row["kind"] for row in summary["modes"]] == ["center", "flip_saddle"]
    assert summary["modes"][1]["multiplier"] == pytest.approx(-1.833928, rel=1e-6)
    assert summary["modes"][0]["multiplier"] is None
    text = str(halo)
    assert "Period 6.433 days: unstable" in text
    assert "tenfold every 24.4 days" in text

    quiet = results["distant_retrograde"]
    assert quiet.stable
    assert quiet.growth == 1.0
    assert quiet.stability_index == 1.0
    assert quiet.efold_days == math.inf
    assert str(quiet).splitlines()[0].endswith("stable")
    assert "tenfold" not in str(quiet)
