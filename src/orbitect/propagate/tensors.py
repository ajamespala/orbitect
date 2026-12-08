r"""High-order state transition tensors: the flow's Taylor expansion past the STM.

The state transition matrix says how a small change in the start moves the
end, to first order. The tensors after it carry the second- and third-order
terms,

.. math::

    \delta x_i(t) = \Phi_{ia}\,\delta x_a
        + \tfrac12 \Phi_{iab}\,\delta x_a \delta x_b
        + \tfrac16 \Phi_{iabc}\,\delta x_a \delta x_b \delta x_c + \dots

and are integrated beside the trajectory, as the matrix is. With
:math:`A = \partial f/\partial x` and its derivatives :math:`A_{ikl}` and
:math:`A_{iklm}` taken along the reference trajectory,

.. math::

    \dot\Phi_{ia} &= A_{ik}\Phi_{ka}, \\
    \dot\Phi_{iab} &= A_{ik}\Phi_{kab} + A_{ikl}\Phi_{ka}\Phi_{lb}, \\
    \dot\Phi_{iabc} &= A_{ik}\Phi_{kabc}
        + A_{ikl}\left(\Phi_{ka}\Phi_{lbc} + \Phi_{kb}\Phi_{lac} + \Phi_{kc}\Phi_{lab}\right)
        + A_{iklm}\Phi_{ka}\Phi_{lb}\Phi_{mc},

starting from the identity and zeros. Every derivative of the dynamics comes
from the model's own equations by automatic differentiation; none is written
by hand.

Reference: R. S. Park and D. J. Scheeres, "Nonlinear mapping of Gaussian
statistics: theory and applications to spacecraft trajectory design",
*Journal of Guidance, Control, and Dynamics* 29 (2006), 1367-1375.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, PropagationError

__all__ = ["FlowExpansion", "flow_expansion"]

_INDEX = "abcdefgh"


@dataclass(frozen=True)
class FlowExpansion:
    """The flow from one time to another, expanded about a reference trajectory.

    All quantities are nondimensional and in the frame of the model that made
    them.

    Attributes
    ----------
    t0, tf : float
        Start and end times.
    x0, xf : numpy.ndarray
        The reference start and where it arrives, shape (n,).
    tensors : tuple of numpy.ndarray
        The derivatives of the end state by the start state: the state
        transition matrix, shape (n, n), then the second-order tensor,
        shape (n, n, n), then the third if asked for. Each is symmetric in
        its start indices.
    """

    t0: float
    tf: float
    x0: NDArray[np.float64]
    xf: NDArray[np.float64]
    tensors: tuple[NDArray[np.float64], ...]

    @property
    def order(self) -> int:
        """Highest order carried: 1 for the matrix alone."""
        return len(self.tensors)

    @property
    def stm(self) -> NDArray[np.float64]:
        """The state transition matrix, shape (n, n)."""
        return self.tensors[0]

    def predict(self, dx0: ArrayLike, order: int | None = None) -> NDArray[np.float64]:
        """Where a start displaced by ``dx0`` arrives, by the expansion.

        Parameters
        ----------
        dx0 : array_like
            Displacement of the start from the reference, shape (n,) or
            (k, n) for several at once.
        order : int, optional
            Use terms up to this order; all that are carried by default.

        Returns
        -------
        numpy.ndarray
            The end state or states, same leading shape as ``dx0``.
        """
        top = self.order if order is None else order
        if not 1 <= top <= self.order:
            raise ValueError(f"order must be between 1 and {self.order}, got {order!r}")
        steps = np.atleast_2d(np.asarray(dx0, dtype=np.float64))
        if steps.shape[1] != self.x0.size:
            raise ValueError(f"dx0 must have {self.x0.size} components")
        ends = np.tile(self.xf, (steps.shape[0], 1))
        factorial = 1.0
        for k in range(1, top + 1):
            factorial *= k
            term = np.broadcast_to(
                self.tensors[k - 1], (steps.shape[0], *self.tensors[k - 1].shape)
            )
            for _ in range(k):
                # Contract the last start index with each displacement.
                term = np.einsum("k...a,ka->k...", term, steps)
            ends = ends + term / factorial
        return ends[0] if np.ndim(dx0) == 1 else ends

    def gaussian(self, covariance: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        r"""Mean and covariance at the end of a Gaussian spread at the start.

        To second order in the flow, for a start that is Gaussian about the
        reference with covariance :math:`P`:

        .. math::

            m_i = x_i(t) + \tfrac12 \Phi_{iab} P_{ab}, \qquad
            P'_{ij} = \Phi_{ia} P_{ab} \Phi_{jb}
                + \tfrac12 \Phi_{iab} \Phi_{jcd} P_{ac} P_{bd} .

        The first-order answer keeps the mean on the reference and only the
        first term of the covariance; the second-order terms are what bend
        the cloud.

        Parameters
        ----------
        covariance : array_like
            Covariance of the start, shape (n, n), nondimensional.

        Returns
        -------
        mean, covariance : numpy.ndarray
            Shapes (n,) and (n, n). With only the matrix carried, the linear
            answer.
        """
        p = np.asarray(covariance, dtype=np.float64)
        n = self.x0.size
        if p.shape != (n, n):
            raise ValueError(f"covariance must have shape ({n}, {n}), got {p.shape}")
        phi = self.stm
        mean = self.xf.copy()
        spread = phi @ p @ phi.T
        if self.order >= 2:
            second = self.tensors[1]
            mean = mean + 0.5 * np.einsum("iab,ab->i", second, p)
            spread = spread + 0.5 * np.einsum("iab,jcd,ac,bd->ij", second, second, p, p)
        return mean, spread


def _derivatives(model: Any, control: NDArray[np.float64] | None, order: int) -> ca.Function:
    """Return the dynamics and their first ``order`` state derivatives, by autodiff."""
    n = int(model.state_dim)
    t = ca.SX.sym("t")
    x = ca.SX.sym("x", n)
    parts = [x[i] for i in range(n)]
    if control is None:
        rates = model.equations(t, parts)
    else:
        rates = model.equations(t, parts, [float(value) for value in control])
    outputs = [ca.vertcat(*rates)]
    for _ in range(order):
        # Each pass adds one state index, as the last one.
        outputs.append(ca.jacobian(ca.vec(outputs[-1]), x))
    return ca.Function("derivatives", [t, x], outputs)


def flow_expansion(
    model: Any,
    x0: ArrayLike,
    t_span: tuple[float, float],
    *,
    order: int = 2,
    control: ArrayLike | None = None,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> FlowExpansion:
    """Integrate a trajectory with its state transition tensors.

    Parameters
    ----------
    model : SymbolicModel or ControlledModel
        Dynamics whose ``equations`` evaluate on symbols. The tensors are in
        the model's own frame and units.
    x0 : array_like
        Reference start, nondimensional, shape (n,).
    t_span : tuple of float
        Start and end times, nondimensional; the end may be earlier.
    order : {1, 2, 3}
        Highest order: 1 is the state transition matrix alone, 2 adds the
        second-order tensor, 3 the third. The number of equations grows as
        n to the power ``order + 1``: 258 at second order for six states,
        1,554 at third.
    control : array_like, optional
        For a model with a control: the control held over the whole span,
        nondimensional, shape (m,). The tensors are then of the flow under
        that thrust, with the vehicle's mass among the states if the model
        carries it.
    rtol, atol : float
        Error tolerances per step, on the state and every tensor entry.

    Returns
    -------
    FlowExpansion

    Raises
    ------
    PropagationError
        If the integration does not reach the end time.
    """
    if order not in (1, 2, 3):
        raise ValueError(f"order must be 1, 2 or 3, got {order!r}")
    n = int(model.state_dim)
    start = np.array(x0, dtype=np.float64)
    if start.shape != (n,) or not np.all(np.isfinite(start)):
        raise ValueError(f"x0 must be {n} finite values")
    held = None if control is None else np.array(control, dtype=np.float64).ravel()
    if held is None and hasattr(model, "control_dim"):
        raise ValueError("a model with a control needs the control held over the span")
    if held is not None and held.shape != (int(model.control_dim),):
        raise ValueError(f"control must have {int(model.control_dim)} components")
    derivatives = _derivatives(model, held, order)
    sizes = [n ** (k + 1) for k in range(order + 1)]
    cuts = np.cumsum(sizes)

    def rates(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        values = derivatives(t, y[:n])
        # CasADi stacks each new index outermost in column order: with
        # Fortran order the indices read (i, k, l, m).
        f = np.array(values[0]).ravel()
        a = [np.array(values[k]).reshape((n,) * (k + 1), order="F") for k in range(1, order + 1)]
        phi = y[cuts[0] : cuts[1]].reshape(n, n)
        out = [f, (a[0] @ phi).ravel()]
        # Contractions are done one pair at a time: each is a small product.
        if order >= 2:
            second = y[cuts[1] : cuts[2]].reshape(n, n, n)
            bent = np.einsum("ikb,ka->iab", np.einsum("ikl,lb->ikb", a[1], phi), phi)
            out.append((np.einsum("ik,kab->iab", a[0], second) + bent).ravel())
        if order >= 3:
            third = y[cuts[2] : cuts[3]].reshape(n, n, n, n)
            mixed = np.einsum("ikbc,ka->iabc", np.einsum("ikl,lbc->ikbc", a[1], second), phi)
            cubic = np.einsum("iklm,mc->iklc", a[2], phi)
            cubic = np.einsum("ikbc,ka->iabc", np.einsum("iklc,lb->ikbc", cubic, phi), phi)
            out.append(
                (
                    np.einsum("ik,kabc->iabc", a[0], third)
                    + mixed
                    + mixed.transpose(0, 2, 1, 3)
                    + mixed.transpose(0, 3, 2, 1)
                    + cubic
                ).ravel()
            )
        return np.concatenate(out)

    y0 = np.zeros(int(cuts[-1]))
    y0[:n] = start
    y0[cuts[0] : cuts[1]] = np.eye(n).ravel()
    t0, tf = float(t_span[0]), float(t_span[1])
    answer = solve_ivp(rates, (t0, tf), y0, method="DOP853", rtol=rtol, atol=atol)
    if not answer.success:
        raise PropagationError(f"the expansion's integration stopped early: {answer.message}")
    end = answer.y[:, -1]
    tensors = tuple(
        end[cuts[k - 1] : cuts[k]].reshape((n,) * (k + 1)) for k in range(1, order + 1)
    )
    return FlowExpansion(t0, tf, start, end[:n].copy(), tensors)
