"""The planar Lyapunov orbits the transfer tests start from."""

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import PeriodicOrbit


def lyapunov(point: int, jacobi: float) -> PeriodicOrbit:
    """The planar Lyapunov orbit around L1 or L2 with a given Jacobi constant."""
    model = CR3BP(EARTH_MOON.mu)
    family = compute_family(
        "lyapunov",
        libration_point=point,
        stability=False,
        stop=lambda x0, _: bool(model.jacobi_constant(x0) < jacobi - 0.01),
    )
    return family.at(jacobi=jacobi)[0]
