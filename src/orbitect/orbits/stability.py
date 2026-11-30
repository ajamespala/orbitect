r"""Stability of periodic orbits: Floquet multipliers, stability indices and modes.

A small deviation :math:`\delta x` from a periodic orbit of period :math:`T` obeys
the linear equation :math:`\delta\dot x = A(t)\,\delta x` with
:math:`A(t + T) = A(t)`. The state transition matrix over one period, the
monodromy matrix :math:`M = \Phi(T, 0)`, carries a deviation across one
revolution, so after :math:`k` revolutions it is :math:`M^k\,\delta x_0`. The
eigenvalues of :math:`M` are the orbit's Floquet multipliers: a deviation along
an eigenvector is multiplied by its multiplier on every revolution.

In an autonomous Hamiltonian system such as the CR3BP the multipliers have a fixed
structure:

* One multiplier is 1, because a shift along the orbit stays a shift along the
  orbit.
* A second is 1, because the orbit belongs to a family: the Jacobi integral pairs
  the first with it.
* The rest come in reciprocal pairs :math:`\lambda, 1/\lambda`, because the flow
  preserves phase-space volume in each canonical plane (:math:`M` is symplectic).

Each pair is summarized by one number, its stability index

.. math::

    \nu = \tfrac12 \left( \lambda + \frac{1}{\lambda} \right).

The index is real when the pair is real or lies on the unit circle. The pair
oscillates without growing when :math:`-1 \le \nu \le 1`, grows on the same side
of the orbit when :math:`\nu > 1`, and grows while switching sides on every
revolution when :math:`\nu < -1`. Two indices that are complex conjugates of each
other mark four multipliers off both the real axis and the unit circle: growth
with rotation.

:func:`stability_indices` computes the indices from traces of powers of
:math:`M`, not from its eigenvalues. Where two pairs meet at 1, which is exactly
where families branch, the eigenvalues of :math:`M` are accurate to only a few
digits, while the traces lose nothing.

The catalog's single stability index, :func:`orbitect.verify.propagation.stability_index`,
is the largest :math:`\tfrac12(|\lambda| + 1/|\lambda|)`. It has no sign, so it
cannot tell the two kinds of growth apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.base import Model
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL
from orbitect.verify.propagation import monodromy

__all__ = ["Floquet", "Mode", "floquet", "multiplier_of", "stability_indices"]

Kind = Literal["center", "saddle", "flip_saddle", "spiral"]

_LABELS: dict[str, str] = {
    "center": "oscillates without growing",
    "saddle": "grows, staying on the same side of the orbit",
    "flip_saddle": "grows, switching sides on every revolution",
    "spiral": "grows while rotating",
}


def stability_indices(monodromy_matrix: ArrayLike, *, trivial: int = 1) -> NDArray[np.complex128]:
    r"""Signed stability indices of a monodromy matrix.

    For a matrix whose eigenvalues come in reciprocal pairs, the sums
    :math:`s = \lambda + 1/\lambda` of the pairs are the roots of a polynomial
    whose coefficients follow from the traces of the matrix's powers:

    .. math::

        \operatorname{tr} M = \sum s_j, \qquad
        \operatorname{tr} M^2 = \sum (s_j^2 - 2), \qquad
        \operatorname{tr} M^3 = \sum (s_j^3 - 3 s_j).

    Pairs known to sit at 1 are taken out first, and the indices are half the
    remaining roots.

    Parameters
    ----------
    monodromy_matrix : array_like, shape (2n, 2n)
        State transition matrix over one period, for ``n`` of 1 to 4.
    trivial : int
        Number of multiplier pairs known to equal 1. An autonomous system with an
        energy integral, such as the CR3BP, has one. A model that depends on time
        has none.

    Returns
    -------
    numpy.ndarray
        The ``n - trivial`` indices, complex, sorted from the largest real part
        down. Imaginary parts are zero unless two indices form a complex pair.

    Raises
    ------
    ValueError
        If the matrix is not square of even size, or more than three indices are
        asked for.
    """
    matrix = np.asarray(monodromy_matrix, dtype=np.float64)
    size = matrix.shape[0] if matrix.ndim == 2 else 0
    if matrix.ndim != 2 or matrix.shape != (size, size) or size % 2 or size == 0:
        raise ValueError(f"expected a square matrix of even size, got shape {matrix.shape}")
    pairs = size // 2
    count = pairs - trivial
    if trivial < 0 or count < 0:
        raise ValueError(f"trivial must be between 0 and {pairs}, got {trivial}")
    if count > 3:
        raise ValueError("at most three stability indices are supported")
    if count == 0:
        return np.zeros(0, dtype=np.complex128)

    # Power sums of s over the pairs that are not known: q_k = sum of s_j**k.
    traces = []
    power = np.eye(size)
    for _ in range(count):
        power = power @ matrix
        traces.append(float(np.trace(power)))
    sums = [traces[0]]
    if count >= 2:
        sums.append(traces[1] + 2.0 * pairs)
    if count >= 3:
        sums.append(traces[2] + 3.0 * traces[0])
    sums = [q - trivial * 2.0 ** (k + 1) for k, q in enumerate(sums)]

    # Newton's identities turn power sums into the polynomial's coefficients.
    roots: NDArray[np.complex128]
    if count == 1:
        roots = np.array([sums[0]], dtype=np.complex128)
    elif count == 2:
        e1 = sums[0]
        e2 = 0.5 * (e1 * sums[0] - sums[1])
        # The larger root first, then the other from the product, so neither
        # loses digits to cancellation.
        root = np.sqrt(complex(e1 * e1 - 4.0 * e2))
        large = 0.5 * (e1 + root) if e1 >= 0.0 else 0.5 * (e1 - root)
        small = e2 / large if large != 0.0 else -large
        roots = np.array([large, small], dtype=np.complex128)
    else:
        e1 = sums[0]
        e2 = 0.5 * (e1 * sums[0] - sums[1])
        e3 = (e2 * sums[0] - e1 * sums[1] + sums[2]) / 3.0
        roots = np.roots([1.0, -e1, e2, -e3]).astype(np.complex128)

    indices = 0.5 * roots
    order = np.lexsort((-indices.imag, -indices.real))
    result: NDArray[np.complex128] = indices[order]
    return result


def multiplier_of(index: complex) -> complex:
    r"""Return the multiplier of a stability index with magnitude at least 1.

    The pair with index :math:`\nu` is :math:`\nu \pm \sqrt{\nu^2 - 1}`. For a pair
    on the unit circle the member with a positive imaginary part is returned.
    """
    nu = complex(index)
    root = np.sqrt(nu * nu - 1.0)
    first, second = nu + root, nu - root
    if abs(abs(first) - abs(second)) <= 1e-12 * abs(first):
        return complex(first if first.imag >= 0.0 else second)
    return complex(first if abs(first) > abs(second) else second)


@dataclass(frozen=True)
class Mode:
    """One reciprocal pair of multipliers of a periodic orbit.

    Attributes
    ----------
    index : complex
        Signed stability index of the pair. Real unless ``kind`` is ``"spiral"``.
    multiplier : complex
        The pair's multiplier with magnitude at least 1; the other is its inverse.
    kind : {"center", "saddle", "flip_saddle", "spiral"}
        ``"center"``: on the unit circle, a bounded oscillation. ``"saddle"``:
        real and positive, growth on one side. ``"flip_saddle"``: real and
        negative, growth that switches sides every revolution. ``"spiral"``:
        complex and off the unit circle.
    efold_time : float
        Time for a deviation along the growing direction to grow by a factor of e,
        nondimensional. Infinite for a center.
    unstable : numpy.ndarray or None
        Unit vector along the growing direction at the orbit's initial state,
        ``[x, y, z, vx, vy, vz]`` in the model's units, shape (d,). A deviation
        along it is multiplied by ``multiplier`` every revolution. None unless the
        mode is a saddle of either kind.
    stable : numpy.ndarray or None
        Unit vector along the decaying direction, multiplied by ``1 / multiplier``
        every revolution. None unless the mode is a saddle of either kind.
    """

    index: complex
    multiplier: complex
    kind: Kind
    efold_time: float
    unstable: NDArray[np.float64] | None = None
    stable: NDArray[np.float64] | None = None

    @property
    def growth(self) -> float:
        """Factor by which a deviation grows in size over one revolution."""
        return abs(self.multiplier)

    @property
    def label(self) -> str:
        """What the mode does, in plain words."""
        return _LABELS[self.kind]


@dataclass(frozen=True)
class Floquet:
    """Linear stability of one periodic orbit.

    Attributes
    ----------
    period : float
        The orbit's period, nondimensional time.
    monodromy : numpy.ndarray
        State transition matrix over one period, shape (d, d).
    modes : tuple of Mode
        One per pair of multipliers that is not fixed at 1, from the largest
        stability index down.
    system : UnitScales
        Unit scales used to report times in days.
    """

    period: float
    monodromy: NDArray[np.float64]
    modes: tuple[Mode, ...]
    system: UnitScales = EARTH_MOON

    @property
    def indices(self) -> NDArray[np.complex128]:
        """Signed stability indices, from the largest real part down."""
        return np.array([mode.index for mode in self.modes], dtype=np.complex128)

    @property
    def stable(self) -> bool:
        """True if no mode grows: the orbit is linearly stable."""
        return all(mode.kind == "center" for mode in self.modes)

    @property
    def dominant(self) -> Mode:
        """The mode that grows fastest; for a stable orbit, the first."""
        return max(self.modes, key=lambda mode: mode.growth)

    @property
    def growth(self) -> float:
        """Largest factor by which a deviation grows over one revolution."""
        return self.dominant.growth

    @property
    def stability_index(self) -> float:
        """The catalog's unsigned index, ``(|l| + 1/|l|) / 2`` for the largest ``l``."""
        growth = self.growth
        return 0.5 * (growth + 1.0 / growth)

    @property
    def efold_days(self) -> float:
        """Days for the fastest-growing deviation to grow by a factor of e."""
        time = self.dominant.efold_time
        return float(units.time_to_days(time, self.system)) if math.isfinite(time) else math.inf

    @property
    def tenfold_days(self) -> float:
        """Days for the fastest-growing deviation to grow tenfold."""
        return self.efold_days * math.log(10.0)

    def summary(self) -> dict[str, Any]:
        """Plain numbers for a table or a front end; keys end in their unit."""
        return {
            "period_days": float(units.time_to_days(self.period, self.system)),
            "stable": self.stable,
            "stability_index": self.stability_index,
            "growth_per_revolution": self.growth,
            "efold_days": self.efold_days,
            "tenfold_days": self.tenfold_days,
            "modes": [
                {
                    "index": mode.index.real if mode.kind != "spiral" else None,
                    "multiplier": mode.multiplier.real if mode.multiplier.imag == 0.0 else None,
                    "growth_per_revolution": mode.growth,
                    "kind": mode.kind,
                    "label": mode.label,
                }
                for mode in self.modes
            ],
        }

    def __str__(self) -> str:
        days = float(units.time_to_days(self.period, self.system))
        lines = [f"Period {days:.3f} days: " + ("stable" if self.stable else "unstable")]
        for mode in self.modes:
            index = f"{mode.index.real:+.6g}"
            if mode.kind == "spiral":
                index += f" {mode.index.imag:+.3g}i"
            lines.append(f"  index {index}: {mode.label}")
        if not self.stable:
            lines.append(
                f"A deviation grows {self.growth:.4g} times per revolution, "
                f"tenfold every {self.tenfold_days:.1f} days"
            )
        return "\n".join(lines)


def _direction(matrix: NDArray[np.float64], multiplier: float) -> NDArray[np.float64]:
    """Return the unit eigenvector of ``matrix`` for its real eigenvalue nearest ``multiplier``."""
    values, vectors = np.linalg.eig(matrix)
    vector = vectors[:, int(np.argmin(np.abs(values - multiplier)))]
    # A real eigenvalue has a real eigenvector, up to a complex factor.
    pivot = vector[int(np.argmax(np.abs(vector)))]
    real: NDArray[np.float64] = np.real(vector / pivot)
    real /= np.linalg.norm(real)
    # Fix the sign: the largest position component is positive.
    half = real.size // 2
    if real[int(np.argmax(np.abs(real[:half])))] < 0.0:
        real = -real
    return real


def floquet(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    trivial: int = 1,
    unit_tol: float = 1e-6,
    directions: bool = True,
    system: UnitScales = EARTH_MOON,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
) -> Floquet:
    r"""Linear stability of a periodic orbit: its multipliers, indices and modes.

    Parameters
    ----------
    model : Model
        Dynamics the orbit is periodic in.
    x0 : array_like
        A state on the orbit, nondimensional.
    period : float
        The orbit's period, nondimensional time.
    trivial : int
        Number of multiplier pairs fixed at 1; see :func:`stability_indices`.
    unit_tol : float
        An index within this of the band from -1 to 1 counts as inside it, and an
        imaginary part smaller than this counts as zero. Computed indices of a
        stable orbit sit on the band's edge to about 1e-9.
    directions : bool
        Also compute each growing mode's growing and decaying directions. The
        decaying one takes a second propagation, backward over one period: it is
        the fastest-growing direction of the backward map, which is far better
        determined than the smallest eigenvalue of the forward one.
    system : UnitScales
        Unit scales for reporting times in days.
    rtol, atol, max_step : float
        Integrator settings; see :func:`orbitect.propagate.propagator.propagate`.

    Returns
    -------
    Floquet
    """
    start = np.asarray(x0, dtype=np.float64)
    forward = monodromy(model, start, period, rtol=rtol, atol=atol, max_step=max_step)
    indices = stability_indices(forward, trivial=trivial)

    kinds: list[Kind] = []
    for index in indices:
        if abs(index.imag) > unit_tol:
            kinds.append("spiral")
        elif index.real > 1.0 + unit_tol:
            kinds.append("saddle")
        elif index.real < -1.0 - unit_tol:
            kinds.append("flip_saddle")
        else:
            kinds.append("center")

    saddles = [kind in ("saddle", "flip_saddle") for kind in kinds]
    backward = None
    if directions and any(saddles):
        backward = monodromy(model, start, -period, rtol=rtol, atol=atol, max_step=max_step)

    modes = []
    for index, kind, saddle in zip(indices, kinds, saddles, strict=True):
        if kind == "center":
            # Snap rounding off the band's edge, so the multiplier is on the circle.
            index = complex(min(1.0, max(-1.0, index.real)))
        elif kind != "spiral":
            index = complex(index.real)
        multiplier = multiplier_of(index)
        growth = abs(multiplier)
        efold = period / math.log(growth) if kind != "center" else math.inf
        unstable = stable = None
        if backward is not None and saddle:
            unstable = _direction(forward, multiplier.real)
            stable = _direction(backward, multiplier.real)
        modes.append(Mode(index, multiplier, kind, efold, unstable, stable))

    return Floquet(float(period), forward, tuple(modes), system)
