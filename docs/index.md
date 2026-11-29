# Orbitect

Orbitect is an open-source Python toolkit for designing, optimizing and verifying
spacecraft trajectories anywhere inside the Moon's orbit, with three-body dynamics
at the core. The name is a placeholder.

The project is in Phase 2: the optimal control engine. It already reproduces the
[MOONSET benchmark](moonset.md) with open solvers, and a first [3D viewer](viewer.md)
lets you pick a start orbit and a destination and see a checked trajectory.

## Quick start

```python
from orbitect.core.frames import Frame, State

# Southern L2 halo initial state (JPL catalog), rotating frame, km and km/s.
s = State.from_dimensional(
    r_km=[3.965212e5, 0.0, -6.967025e4],
    v_kms=[0.0, -9.481664e-2, 0.0],
    t_s=0.0,
    frame=Frame.ROTATING,
)
s.x  # nondimensional state
s.to_frame(Frame.INERTIAL)  # same physical state, inertial frame
```

```{toctree}
:maxdepth: 2

conventions
orbits
moonset
viewer
api
```
