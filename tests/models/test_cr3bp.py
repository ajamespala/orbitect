import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models import cr3bp

from tolerances import EPS, THESIS_7SIG_RTOL

MU = EARTH_MOON.mu
MUS = [MU, 3.0e-6, 0.1, 0.5]


def sample_states(n: int, seed: int = 0) -> np.ndarray:
    """Random states at least 0.05 LU from both primaries, where derivatives are tame."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        x = rng.uniform(-1.5, 1.5, size=6)
        d1 = np.linalg.norm(x[:3] - [-MU, 0, 0])
        d2 = np.linalg.norm(x[:3] - [1 - MU, 0, 0])
        if min(d1, d2) > 0.05:
            out.append(x)
    return np.array(out)


STATES = sample_states(50)


# --- Equations of motion --------------------------------------------------------


def test_eom_hand_computed_point() -> None:
    # On the +z axis above the barycenter with mu = 0.5 both primaries are at
    # distance r = sqrt(0.25 + 1), so by symmetry the in-plane pulls cancel and
    # z'' = -z / r^3. Velocity (1, 2, 3) adds Coriolis terms (+2*vy, -2*vx).
    r3 = 1.25**1.5
    f = cr3bp.eom(0.0, [0, 0, 1, 1, 2, 3], 0.5)
    np.testing.assert_allclose(f, [1, 2, 3, 4, -2, -1 / r3], rtol=4 * EPS, atol=4 * EPS)


def test_eom_is_gradient_of_pseudo_potential_at_rest() -> None:
    # With zero velocity the acceleration is grad(Omega). Central differences with
    # h = 1e-6 are good to about h^2 * |Omega'''| + eps / h ~ 1e-8 away from the primaries.
    h = 1e-6
    for x in STATES[:10]:
        r = x[:3]
        grad = [
            (cr3bp.pseudo_potential(r + h * e, MU) - cr3bp.pseudo_potential(r - h * e, MU))
            / (2 * h)
            for e in np.eye(3)
        ]
        acc = cr3bp.eom(0.0, [*r, 0, 0, 0], MU)[3:]
        np.testing.assert_allclose(acc, grad, rtol=1e-7, atol=1e-7)


def test_eom_ignores_time_and_batches() -> None:
    np.testing.assert_array_equal(cr3bp.eom(0.0, STATES, MU), cr3bp.eom(123.0, STATES, MU))
    for i in (0, 7, 31):
        np.testing.assert_allclose(
            cr3bp.eom(0.0, STATES, MU)[i], cr3bp.eom(0.0, STATES[i], MU), rtol=4 * EPS
        )


@pytest.mark.parametrize("mu", MUS)
def test_lagrange_points_are_equilibria(mu: float) -> None:
    pts = cr3bp.lagrange_points(mu)
    rest = np.hstack([pts, np.zeros((5, 3))])
    # Residual acceleration is limited by rounding in terms of size ~1/d^2, where d
    # is the distance to the nearest primary (small for L1 and L2 at small mu).
    d = np.minimum(
        np.linalg.norm(pts - [-mu, 0, 0], axis=1), np.linalg.norm(pts - [1 - mu, 0, 0], axis=1)
    )
    residual = np.abs(cr3bp.eom(0.0, rest, mu)).max(axis=1)
    assert np.all(residual <= 64 * EPS / d**3)


def test_lagrange_points_layout_and_known_values() -> None:
    l1, l2, l3, l4, l5 = cr3bp.lagrange_points(MU)
    assert l3[0] < -MU < l1[0] < 1 - MU < l2[0]
    # Earth-Moon collinear points for mu = 0.01215 (Szebehely 1967; Koon et al. 2011).
    np.testing.assert_allclose([l1[0], l2[0], l3[0]], [0.83692, 1.15568, -1.00506], atol=1e-5)
    # Triangular points are one length unit from each primary.
    for p in (l4, l5):
        np.testing.assert_allclose(np.linalg.norm(p - [-MU, 0, 0]), 1.0, rtol=4 * EPS)
        np.testing.assert_allclose(np.linalg.norm(p - [1 - MU, 0, 0]), 1.0, rtol=4 * EPS)
    assert l4[1] > 0 > l5[1]


def test_lagrange_points_hill_limit() -> None:
    # For small mu, L1 and L2 sit about (mu/3)^(1/3) from the smaller primary.
    mu = 1e-9
    pts = cr3bp.lagrange_points(mu)
    hill = (mu / 3) ** (1 / 3)
    np.testing.assert_allclose(1 - mu - pts[0, 0], hill, rtol=1e-3)
    np.testing.assert_allclose(pts[1, 0] - (1 - mu), hill, rtol=1e-3)


@pytest.mark.parametrize("mu", [0.0, -0.1, 0.6])
def test_lagrange_points_reject_bad_mu(mu: float) -> None:
    with pytest.raises(ValueError):
        cr3bp.lagrange_points(mu)


# --- Jacobian -------------------------------------------------------------------


def test_jacobian_matches_complex_step() -> None:
    # The model is built from arithmetic and powers only, so it accepts complex
    # input. Im f(x + i*h*e_j) / h is df/dx_j with no subtraction error, so this
    # checks the analytic Jacobian to rounding.
    h = 1e-30
    for x in STATES:
        cs = np.empty((6, 6))
        for j in range(6):
            xc = x.astype(complex)
            xc[j] += 1j * h
            cs[:, j] = np.imag(np.array(cr3bp._rhs(xc, MU))) / h
        scale = np.abs(cs).max()
        np.testing.assert_allclose(cr3bp.jacobian(x, MU), cs, rtol=0, atol=32 * EPS * scale)


def test_jacobian_matches_central_differences() -> None:
    # Independent of the complex-step trick. Error ~ h^2 * |f'''| + eps * |f| / h.
    h = 1e-6
    for x in STATES:
        fd = np.empty((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = h
            fd[:, j] = (cr3bp.eom(0.0, x + e, MU) - cr3bp.eom(0.0, x - e, MU)) / (2 * h)
        scale = np.abs(fd).max()
        np.testing.assert_allclose(cr3bp.jacobian(x, MU), fd, rtol=0, atol=1e-6 * scale)


def test_jacobian_structure() -> None:
    A = cr3bp.jacobian(STATES, MU)
    assert A.shape == (50, 6, 6)
    np.testing.assert_array_equal(A[:, :3, :3], 0.0)
    np.testing.assert_array_equal(A[:, :3, 3:], np.broadcast_to(np.eye(3), (50, 3, 3)))
    coriolis = [[0, 2, 0], [-2, 0, 0], [0, 0, 0]]
    np.testing.assert_array_equal(A[:, 3:, 3:], np.broadcast_to(coriolis, (50, 3, 3)))
    # Phase-space volume is preserved: trace(A) = 0 exactly.
    np.testing.assert_array_equal(np.trace(A, axis1=1, axis2=2), 0.0)


@pytest.mark.parametrize("mu", MUS)
def test_hessian_is_symmetric_with_trace_two(mu: float) -> None:
    # Gravity is harmonic (Laplace), so only the centrifugal term contributes: 1 + 1 + 0.
    H = cr3bp.pseudo_potential_hessian(STATES[:, :3], mu)
    np.testing.assert_array_equal(H, np.swapaxes(H, 1, 2))
    scale = np.abs(H).max(axis=(1, 2))
    np.testing.assert_allclose(
        np.trace(H, axis1=1, axis2=2), 2.0, rtol=0, atol=16 * EPS * scale.max()
    )


# --- Jacobi constant ------------------------------------------------------------


def test_jacobi_constant_is_stationary_along_the_flow() -> None:
    # dC/dt = grad(C) . f = 0. grad(C) = [2*grad(Omega), -2*v] and grad(Omega) is
    # the acceleration at rest.
    for x in STATES:
        grad_omega = cr3bp.eom(0.0, [*x[:3], 0, 0, 0], MU)[3:]
        grad_c = np.concatenate([2 * grad_omega, -2 * x[3:]])
        f = cr3bp.eom(0.0, x, MU)
        scale = np.abs(grad_c * f).max()
        assert abs(grad_c @ f) <= 16 * EPS * scale


def test_jacobi_constant_of_thesis_halo() -> None:
    # Southern L2 halo from the JPL catalog, as quoted to 7 digits in the MOONSET
    # thesis (Appendix A): C = 3.051240.
    x = units.state_to_nd([3.965212e5, 0.0, -6.967025e4, 0.0, -9.481664e-2, 0.0])
    np.testing.assert_allclose(cr3bp.jacobi_constant(x, MU), 3.051240, rtol=THESIS_7SIG_RTOL)


def test_jacobi_constant_at_l4_and_batching() -> None:
    # At L4 or L5, r1 = r2 = 1, so Omega = (3 - mu + mu^2) / 2 and C = 3 - mu + mu^2.
    l4 = cr3bp.lagrange_points(MU)[3]
    c = cr3bp.jacobi_constant([*l4, 0, 0, 0], MU)
    np.testing.assert_allclose(c, 3 - MU + MU**2, rtol=4 * EPS)
    assert cr3bp.jacobi_constant(STATES, MU).shape == (50,)


def test_jacobi_constants_of_lagrange_points_are_ordered() -> None:
    # C(L1) > C(L2) > C(L3) > C(L4) = C(L5): the order in which the zero-velocity
    # curves open as energy rises.
    pts = cr3bp.lagrange_points(MU)
    c = cr3bp.jacobi_constant(np.hstack([pts, np.zeros((5, 3))]), MU)
    assert c[0] > c[1] > c[2] > c[3]
    np.testing.assert_allclose(c[3], c[4], rtol=4 * EPS)


# --- Shapes ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("func", "bad"),
    [
        (lambda a: cr3bp.eom(0.0, a, MU), np.zeros(5)),
        (lambda a: cr3bp.jacobian(a, MU), np.zeros((2, 7))),
        (lambda a: cr3bp.jacobi_constant(a, MU), np.zeros(3)),
        (lambda a: cr3bp.pseudo_potential(a, MU), np.zeros(6)),
        (lambda a: cr3bp.pseudo_potential_hessian(a, MU), np.zeros(2)),
    ],
)
def test_wrong_shapes_are_rejected(func, bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        func(bad)
