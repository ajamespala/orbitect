# Learned warm starts

A local solve spends most of its time getting from a crude guess to the
neighbourhood of the answer. Across a family of problems that differ in a few
numbers, the answers change smoothly with those numbers, so a model fitted to
answers already found can propose a start much closer than a crude guess.
This page fits such models to the solver's own verified answers and measures
what they save.

```python
import numpy as np

from orbitect.optimize.learn import (
    ProblemFamily,
    Interpolant,
    collect,
    compare_starts,
    nearest_start,
)
from orbitect.verify.benchmarks import escape_problem


def build(values):
    return escape_problem(a_max_ms2=values[0] * 1e-3, keepout_km=values[1])


family = ProblemFamily(
    ("Thrust acceleration, mm/s^2", "Keep-out radius, km"),
    [0.9, 54000.0],
    [1.5, 64000.0],
    build,
)
data = collect(family, 6, seed=0)  # solve, keep what converges and flies
tests = family.sample(1, seed=99)  # a problem the models have not seen
starts = {"nearest": nearest_start(data), "interpolant": Interpolant(data)}
print(compare_starts(family, starts, tests))
```

## The idea

**A family.** A `ProblemFamily` is a way to build a problem from a few parameters
$\theta$, each with a range: a thrust level, the radius of a keep-out zone, a
distance to reach. `collect` draws parameter values evenly over the ranges (a
Latin hypercube, so few draws still cover them), solves each problem from its
cold start, and keeps an answer only if the solve converged and the answer
passes the feasibility report. Every answer is stored on one fixed grid of
flight fractions $\tau \in [0, 1]$: the flight time $t_f$, the states
$x(\tau)$ and the controls $u(\tau)$.

**Three proposers**, from the simplest up. Each maps $\theta$ to a starting
trajectory.

- *Nearest.* The answer of the solved problem whose parameters are closest.
  It is the baseline any model has to beat.
- *Interpolant.* Radial basis functions (thin-plate splines) through every
  example: exact at the examples, smooth between them. No training, no
  dependency beyond SciPy.
- *Neural.* A small network $g_w$, two hidden layers of 64 with tanh between
  them, fitted by minimizing the mean squared error over the examples with
  inputs and outputs scaled to zero mean and unit spread,

  $$
  \min_w\ \frac1N \sum_{i=1}^N
  \bigl\lVert g_w(\hat\theta_i) - \hat y_i \bigr\rVert^2
  + \alpha \lVert W \rVert^2 ,
  \qquad y = \bigl(t_f,\ x(\tau_1), \dots, x(\tau_K),\ u(\tau_1), \dots, u(\tau_K)\bigr),
  $$

  by Adam, with the gradient from JAX's automatic differentiation. Once
  fitted it is evaluated with NumPy, so using it needs no JAX.

**Nothing learned is trusted.** A proposal is only a starting trajectory. The
optimizer refines it, the feasibility report flies the result and the
Pontryagin report checks it, exactly as for any other start. Learning changes
how long a solve takes, never what counts as an answer. `find_trajectory`
packages that: several proposals for a new problem, each refined and put
through both reports, the best verified one returned.

**How a proposal is best used.** A crude start wants the ordinary solve: a
uniform first mesh, and unknowns pushed off their bounds to begin with. A
proposal that is already close wants the opposite: its own grid, which is
dense where the thrust is, and a warm start that leaves it where it is.
`solve_from_proposal` does that, and `compare_starts` lets each kind of start
bring its own solve.

## Pitfalls

- *Interpolating across two local optima gives neither.* If neighbouring
  examples sit in different basins, a blend of them is a trajectory of no
  kind. The solver usually recovers, at the cost of time; `same_answer` in
  the comparison counts how often each start reached the cheapest answer any
  start found.
- *Outside the examples a model guesses.* Proposals are only as good as the
  coverage of the family's ranges. Draw test problems from the same ranges,
  and do not expect a model fitted to one orbit to help with another.
- *Few examples, big network.* Forty examples and thousands of weights fit
  exactly and can bend wildly between examples; the small weight penalty
  $\alpha$ and the tanh layers keep it smooth. With this little data the
  interpolant is as good, and the table below says so.
- *Time the whole solve.* A good start can lower the first solve's
  iterations and still need the same mesh refinement passes. The comparison
  times everything from making the start to the last pass.
- *The examples cost something too.* Forty cold solves buy the model. It pays
  only for a family solved many more times than that: a trade study, a
  sweep, an interactive tool.

Reference: D. Izzo and E. Öztürk, "Real-time guidance for low-thrust
transfers using deep neural networks", *Journal of Guidance, Control, and
Dynamics* (2021), on networks trained on optimal trajectories. The citation
was checked against the authors' institutional listing; the paper itself was
not read here.

## Measured on the benchmark's escape

The family is the benchmark's reference escape with two numbers varied: the
thrust acceleration on each axis from 0.9 to 1.5 mm/s^2 and the keep-out
radius from 54,000 to 64,000 km. Forty problems were solved cold for the
examples (all forty converged and fly; 638 s of solving, a median of 10 s
each). The network took 4 s to fit. Twelve further problems, drawn with a
different seed, were then solved from each kind of start, on a machine doing
nothing else.

| Start | Solved and fly | Median time | Total time | Total, against cold |
| --- | --- | --- | --- | --- |
| Cold (burn, then coast) | 11 of 12 | 10.6 s | 317 s | |
| Nearest example | 12 of 12 | 9.6 s | 130 s | 37% less |
| Interpolant | 12 of 12 | 9.4 s | 126 s | 39% less |
| Neural network | 12 of 12 | 9.7 s | 128 s | 38% less |
| Nearest, as it stands | 12 of 12 | 9.3 s | 110 s | 48% less |
| Interpolant, as it stands | 12 of 12 | 9.1 s | 110 s | 49% less |
| Neural network, as it stands | 12 of 12 | 8.0 s | 120 s | 45% less |

"As it stands" is `solve_from_proposal`: the proposal's own grid and a warm
start. The saving in the last column is over the problems both starts
solved. Every answer from a learned start is the cheapest any start found
for its problem.

What the table says:

- **Learned starts cut the total solve time by 37 to 49 percent** on problems
  the models had not seen, and all of them solved all twelve.
- **The saving is in the tail, not the middle.** A typical solve is about a
  tenth faster. The cold start's total is carried by four solves of 24, 39,
  44 and 125 s, where the first mesh's answer was poor and refinement had to
  work for it, and by one that converged to something that does not fly. From
  a learned start no solve went that way.
- **The network is not better than the simplest thing.** With forty examples
  and two parameters, the nearest example's answer does as well as the
  interpolant and the network. The network's median is the lowest when its
  proposal is used as it stands (8.0 s), and its total is not. A network
  starts to earn its keep when the family has more parameters than a table
  of neighbours can cover, which this one does not.
- **The examples cost 638 s.** At 190 s saved over twelve problems, they pay
  for themselves after about forty more solves of the family.

The gate asks whether neural warm starts cut solve time across a family of
problems, measured on the benchmark. They do, by 38 to 45 percent in total.
So does the nearest neighbour, and that belongs beside the claim.

## Settings

| Call | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `ProblemFamily` | `names`, `lower`, `upper`, `build` | | The parameters, their ranges, and how a problem is built from them |
| | `cold` | `burn_coast_guess` | The start used when nothing has been learned |
| `collect` | `count`, `seed` | | Problems to attempt, and the seed of the draw |
| | `points` | 60 | Grid points every answer is stored on |
| | `solver`, `solve_seconds` | `solve`, 120 | The local solve and its time limit |
| | `max_seconds`, `progress` | none | Time limit on the whole collection, and progress reports |
| `Interpolant` | `smoothing` | 0 | Zero passes through every example; larger fits them loosely |
| `NeuralWarmStart.fit` | `hidden` | (64, 64) | Width of each hidden layer |
| | `epochs`, `rate`, `decay` | 2000, 3e-3, 1e-5 | Passes over the data, step size, and the weight penalty $\alpha$ |
| | `seed` | 0 | Seed of the starting weights |
| `compare_starts` | `proposers` | | Kinds of start by name; a pair of a proposer and a solver gives a kind its own solve |
| | `solver`, `solve_seconds`, `cold` | `solve`, 120, on | The local solve, its time limit, and whether to include the cold start |
| `find_trajectory` | `proposers`, `cold` | | Proposals to refine and check; optionally the cold start too |

The network needs JAX, an optional extra: `pip install "orbitect[learn]"`.
Everything else on this page runs without it.

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `collect(family, count)` | A `Dataset`: `examples`, `parameters`, `summary()`, `save(path)` | One cold solve a problem: 7 minutes for 40 on the escape family. Takes `max_seconds` and `progress` |
| `Dataset.load(family, path)` | The `Dataset` a `save` wrote | Instant |
| `nearest_start(data)` | A proposer: parameter values to a `Guess` | Instant |
| `Interpolant(data)` | A proposer | Instant |
| `NeuralWarmStart.fit(data)` | A proposer, with `losses` | 4 s for 40 examples and 4,000 passes |
| `compare_starts(family, proposers, parameters)` | A `StartComparison`: `rows()`, `summary()`, `speedup(name)`, `trials` | One solve a start a problem. Takes `progress` |
| `find_trajectory(family, parameters, proposers)` | The best verified `Solution`, and one dictionary per proposal: `start`, `converged`, `flies`, `optimal`, `cost`, `time_s`, `status` | One solve and two reports a proposal |
| `solve_from_proposal(problem, guess, seconds)` | A `Solution`, solved on the proposal's own grid as a warm start | As `solve` |
