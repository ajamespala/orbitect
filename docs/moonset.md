# MOONSET benchmark

MOONSET is the acceptance test for the optimal control engine: a minimum-propellant
disposal of a spacecraft from a southern L2 halo orbit, out of the Earth-Moon
system and into orbit around the Sun. It comes from the MOONSET thesis, which solved
it with the commercial solver DIDO. Here it is solved with open tools only, and
checked.

## The problem

| Piece | Value |
| --- | --- |
| Dynamics | Earth-Moon CR3BP, rotating frame |
| Start | apolune of the southern L2 halo from JPL's catalog (period 6.43 days) |
| Control | acceleration on each axis, at most 0.001 m/s² (1 N on 1,000 kg) |
| Keepout | stay at least 62,112 km from the Moon |
| End | at least 1.5 million km from the Earth-Moon barycenter, at any time |
| Cost | per-axis control effort, the integral of $\lvert u_x\rvert + \lvert u_y\rvert + \lvert u_z\rvert$ |

## Solving it

```python
from orbitect.optimize import burn_coast_guess, solve
from orbitect.verify.benchmarks import moonset_problem
from orbitect.verify.feasibility import feasibility_report

problem = moonset_problem()
guess = burn_coast_guess(problem)  # a crude trajectory that gets there
solution = solve(problem, guess)  # collocation with mesh refinement
report = feasibility_report(solution)

print(f"{solution.delta_v_ms:.1f} m/s in {solution.duration_days:.0f} days")
print(report)
```

Three steps run under the hood. Burn-then-coast shooting tries simple thrust
patterns until one reaches the target. Hermite-Simpson collocation, solved by IPOPT
through CasADi, turns that into a local optimum. The mesh is then refined until the
solution matches the propagator, respects the keepout sphere between nodes and
resolves each thrust switch.

## Result

![Flown trajectory, thrust per axis and distance from the Moon](images/moonset_part1.png)

The answer is a single burn at the start: full thrust along $+x$ for 2.5 days and
along $-z$ for the first 1.4, then a ballistic flight that hooks over the Moon,
grazes the keepout sphere and spirals out.

| | Thesis (DIDO) | Orbitect (IPOPT) | Difference |
| --- | --- | --- | --- |
| Delta-v | 264.7 m/s | 265.2 m/s | +0.2% |
| Minimized cost (nondimensional) | 0.3317 | 0.3311 | -0.2% |
| Flight time | about 44 days | 42.8 days | |
| Propellant, 1,000 kg at 3,000 m/s | 84.4 kg | 84.6 kg | |
| Flown position error, average | 51.2 km | 0.02 km | |
| Flown position error, endpoint | 131.7 km | 0.07 km | |

The delta-v is the Euclidean one, the integral of the thrust acceleration's
magnitude. The cost is what both solvers minimize. The flight time is not pinned
down by the problem, since coasting is free.

## Is it flyable?

The feasibility report keeps only the starting state and the thrust history, flies
them through the propagator with the same dynamics model and checks the result:

```text
Test                                                     Desired        Value  Status
-------------------------------------------------------------------------------------
Initial state error                                            0            0  pass
Final distance from barycenter: margin at the end [km]  >= -0.39       1.3027  pass
Control bounds: smallest margin [m/s^2]                     >= 0  6.94254e-11  pass
Lunar keepout: smallest margin [km]                     >= -0.39    -0.339138  pass
Average position error [km]                                <= 39    0.0201609  pass
Average velocity error [m/s]                            <= 0.102  5.77834e-05  pass
Endpoint position error [km]                               <= 39    0.0689676  pass
Endpoint velocity error [m/s]                           <= 0.102   0.00017631  pass
-------------------------------------------------------------------------------------
PASS: the trajectory can be flown
```

An optimal trajectory rides its active constraints, so the flown path touches the
keepout sphere with no margin to spare. The check allows 0.39 km (one millionth of
the Earth-Moon distance) for integration error; the flown path dips 0.34 km inside
a 62,112 km sphere between mesh nodes.

## Notes on the thesis formulation

- The thesis writes the keepout constraint as radius < squared distance (Eq. 3.5).
  Distance ≥ radius is used here, which matches the thesis figures.
- 264.7 m/s is the Euclidean delta-v of the solution, not the minimized quantity.
  The minimized per-axis effort is 0.3317 nondimensional, or 337.5 m/s.
- With a bound on each axis, two axes firing together give 1.41 times the
  single-axis acceleration. A vehicle with one thruster needs a bound on the
  magnitude instead; that variant is not solved yet.
- This is a local optimum. Whether a cheaper disposal exists is a question for the
  global search in a later phase.
