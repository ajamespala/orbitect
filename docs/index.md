# Orbitect

Orbitect is an open-source Python toolkit for designing, optimizing and verifying
spacecraft trajectories anywhere inside the Moon's orbit, with three-body dynamics
at the core. The name is a placeholder.

The optimal control engine reproduces the [halo escape example](escape.md) with
open solvers. Every answer can be flown through the propagator to check that it
is feasible, tested against Pontryagin's conditions to check that it is a local
optimum, and priced: what each limit in the problem costs. The
[guide](guide.md) shows how to pose, scan, solve and verify a trajectory, and a
first [3D viewer](viewer.md) lets you pick a start orbit and a destination and see
a checked trajectory.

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
families
guide
problems
robust
earth
transfers
escape
disposal
stationkeeping
learn
fidelity
viewer
benchmarks
search
api
```
