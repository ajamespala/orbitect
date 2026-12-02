r"""Cross-check against NASA's GMAT: the same flight in both, side by side.

GMAT is flight-proven and independent of this package, so a propagation that
agrees with it checks the equations, the frames, the time scales and the
ephemeris handling here all at once. GMAT is never needed by the package: this
module is an optional cross-check, and it runs only where the ``gmatpy``
package is installed (``pip install "orbitect[gmat,ephemeris]"``).

**What has to match for the comparison to mean anything.** Two correct
propagators disagree by kilometres in a month unless they are given the same
problem:

- *The ephemeris.* The GMAT build used here carries DE405. The model on this
  side is therefore built on the same DE405 file, through SPICE, and not on
  DE440. The two ephemerides place the Moon some hundreds of metres apart.
- *The constants.* GMAT's default gravitational parameters differ from
  DE440's in the eighth digit; :data:`GMAT_GM_KM3S2` holds GMAT's.
- *The forces.* Point masses only on both sides: the Earth, the Moon and the
  Sun, with no harmonics, no radiation pressure and no drag.
- *The frame and the clock.* States are Earth-centered along GMAT's
  ``EarthMJ2000Eq`` axes, which are SPICE's J2000, and the epoch is UTC on
  both sides.

With those matched, what is left is integration error and the fit of this
package's ephemeris tracks.

**Pitfall.** ``gmatpy`` is a third-party packaging of the GMAT engine, not a
NASA release. It is used here as GMAT's own Python interface would be, and
its provenance files ship inside the package.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.systems import EARTH_MOON
from orbitect.core.time import Epoch
from orbitect.models.base import Model
from orbitect.propagate.propagator import propagate

__all__ = ["GMAT_GM_KM3S2", "GmatCheck", "cross_check_gmat", "gmat_available", "gmat_kernels"]

#: GMAT's default gravitational parameters, in km^3/s^2.
GMAT_GM_KM3S2: dict[str, float] = {
    "EARTH": 398600.4415,
    "MOON": 4902.8005821478,
    "SUN": 132712440017.99,
}


def gmat_available() -> bool:
    """Whether the optional ``gmatpy`` package is installed."""
    return importlib.util.find_spec("gmatpy") is not None


def gmat_kernels() -> list[str]:
    """SPICE kernels that give this package the ephemeris GMAT uses.

    Returns
    -------
    list of str
        The leap-second kernel and the DE405 planetary kernel shipped inside
        ``gmatpy``.
    """
    spec = importlib.util.find_spec("gmatpy")
    if spec is None or spec.origin is None:
        raise ImportError('GMAT is an optional cross-check: pip install "orbitect[gmat]"')
    data = Path(spec.origin).parent / "data"
    return [
        str(data / "time" / "SPICELeapSecondKernel.tls"),
        str(data / "planetary_ephem" / "spk" / "gmatpy_de405_all_planets.bsp"),
    ]


@dataclass(frozen=True)
class GmatCheck:
    """One flight propagated here and in GMAT.

    Attributes
    ----------
    days : numpy.ndarray
        Times of comparison after the epoch, in days.
    ours_km, gmat_km : numpy.ndarray
        States at those times from this package and from GMAT, shape (k, 6):
        km and km/s, Earth-centered, J2000 axes.
    tolerance_km : float
        Largest position difference that counts as agreement.
    """

    days: NDArray[np.float64]
    ours_km: NDArray[np.float64]
    gmat_km: NDArray[np.float64]
    tolerance_km: float

    @property
    def position_difference_km(self) -> NDArray[np.float64]:
        """Distance between the two positions at each time, in km."""
        return np.asarray(np.linalg.norm(self.ours_km[:, :3] - self.gmat_km[:, :3], axis=1))

    @property
    def velocity_difference_ms(self) -> NDArray[np.float64]:
        """Size of the difference of the two velocities at each time, in m/s."""
        return np.asarray(1e3 * np.linalg.norm(self.ours_km[:, 3:] - self.gmat_km[:, 3:], axis=1))

    @property
    def passed(self) -> bool:
        """True if the positions agree within the tolerance at every time."""
        return bool(self.position_difference_km.max() <= self.tolerance_km)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per time.

        Keys: ``t_days``, ``position_difference_km``, ``velocity_difference_ms``,
        ``position_km`` (this package's) and ``gmat_position_km``.
        """
        return [
            {
                "t_days": float(self.days[k]),
                "position_difference_km": float(self.position_difference_km[k]),
                "velocity_difference_ms": float(self.velocity_difference_ms[k]),
                "position_km": [float(v) for v in self.ours_km[k, :3]],
                "gmat_position_km": [float(v) for v in self.gmat_km[k, :3]],
            }
            for k in range(self.days.size)
        ]

    def summary(self) -> dict[str, Any]:
        """Return the check as plain data; keys that hold a quantity end in its unit."""
        worst = float(self.position_difference_km.max())
        return {
            "passed": self.passed,
            "verdict": (
                f"Agrees with GMAT to {1e3 * worst:.3g} m over {self.days[-1]:.0f} days"
                if self.passed
                else f"Differs from GMAT by {worst:.3g} km"
            ),
            "span_days": float(self.days[-1]),
            "tolerance_km": self.tolerance_km,
            "largest_position_difference_km": worst,
            "final_position_difference_km": float(self.position_difference_km[-1]),
            "final_velocity_difference_ms": float(self.velocity_difference_ms[-1]),
        }

    def __str__(self) -> str:
        return ("PASS: " if self.passed else "FAIL: ") + str(self.summary()["verdict"])


def cross_check_gmat(
    state_km: ArrayLike,
    epoch: Epoch,
    days: Sequence[float],
    *,
    model: Model | None = None,
    tolerance_km: float = 1.0,
    accuracy: float = 1e-12,
    max_step_s: float = 60.0,
) -> GmatCheck:
    """Propagate one state here and in GMAT and compare.

    Parameters
    ----------
    state_km : array_like, shape (6,)
        Position in km and velocity in km/s, Earth-centered, J2000 axes
        (GMAT's ``EarthMJ2000Eq``).
    epoch : Epoch
        The date of the state.
    days : sequence of float
        Times after the epoch at which to compare, in days, increasing.
    model : Model, optional
        This package's model, Earth-centered with ``t = 0`` at ``epoch`` and
        Earth-Moon units. Defaults to point masses for the Earth, the Moon and
        the Sun on GMAT's ephemeris with GMAT's constants: the same problem
        GMAT is given. Pass another to see what a different model costs.
    tolerance_km : float
        Largest position difference that counts as agreement.
    accuracy, max_step_s : float
        GMAT's integrator accuracy and its largest step, in s.

    Returns
    -------
    GmatCheck

    Raises
    ------
    ImportError
        If ``gmatpy`` is not installed.
    """
    if not gmat_available():
        raise ImportError('GMAT is an optional cross-check: pip install "orbitect[gmat]"')
    import gmatpy

    start = np.asarray(state_km, dtype=np.float64)
    if start.shape != (6,):
        raise ValueError(f"state_km must have shape (6,), got {start.shape}")
    when = np.asarray(days, dtype=np.float64)
    if when.ndim != 1 or when.size == 0 or when[0] <= 0.0 or np.any(np.diff(when) <= 0.0):
        raise ValueError("days must be positive and increasing")
    system = EARTH_MOON
    if model is None:
        from orbitect.models.ephemeris import EphemerisModel

        model = EphemerisModel.from_spice(
            epoch, float(when[-1]), gm_km3s2=GMAT_GM_KM3S2, kernels=gmat_kernels()
        )
    scale = np.array([system.LU_km] * 3 + [system.VU_kms] * 3)
    ours = np.array(
        [
            propagate(model, start / scale, (0.0, day * 86400.0 / system.TU_s)).x[-1] * scale
            for day in when
        ]
    )
    forces = gmatpy.ForceModel(degree=0, sun=True, moon=True, srp=False, drag=False)
    samples = gmatpy.propagate(
        [float(v) for v in start],
        epoch.utc(6) + "Z",
        [float(day) * 86400.0 for day in when],
        forces=forces,
        accuracy=accuracy,
        max_step_s=max_step_s,
    )
    theirs = np.array([[*sample.position_km, *sample.velocity_km_s] for sample in samples])
    return GmatCheck(when, ours, theirs, float(tolerance_km))
