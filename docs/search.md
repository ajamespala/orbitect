# Global search

Every solver in this package is local: it starts from a trajectory and walks
downhill to the nearest answer that meets the first-order conditions. A
problem with a keep-out zone, a free flight time or a lunar pass has several
such answers, and which one a solve returns depends on where it started. A
global search wraps the local solver in a plan for where to start it, and
reports what it found, how often, and for what budget.

```python
from orbitect.optimize.search import global_search
from orbitect.verify.benchmarks import escape_problem

problem = escape_problem()
result = global_search(
    problem,
    starts=16,
    hops=8,
    seed=0,
    seed_problem=escape_problem(keepout_km=None),
)
print(result)
print(result.verdict)
```

## The idea

Call $L$ the local solve: it takes a starting trajectory $x$ to a local
optimum $L(x)$ with cost $J(L(x))$. The set of starts that end at one optimum
is its basin.

**Multi-start.** Solve from $n$ starts drawn independently and keep the
cheapest answer that flies. If the basin of the best answer catches a fraction
$p$ of the starts, the chance that all $n$ miss it is

$$
P_\text{miss} = (1 - p)^n ,
$$

so 16 starts find a basin that catches a fifth of them 97 times in 100, and
one that catches a fiftieth only 28 times in 100. Multi-start is honest and
simple, and it wastes most of its work where one basin is wide: every start
that lands there solves the same problem again.

**Monotonic basin hopping.** Take the best answer so far, disturb it, solve
from the disturbed trajectory, and move there only if the new answer is
cheaper:

$$
x_{k+1} =
\begin{cases}
L(x_k + \delta_k) & \text{if } J\bigl(L(x_k + \delta_k)\bigr) < J(x_k), \\
x_k & \text{otherwise.}
\end{cases}
$$

The cost never rises, which is what monotonic means. It pays where good
answers sit near each other, in a funnel: a short hop from a good answer has a
better chance of landing in a better basin than a fresh start has. Here each
hop from an answer that has not paid is longer than the last, and after
`patience` hops without a gain the search moves to the next cheapest answer
and hops from there.

**Where the starts come from.** A start has to be a trajectory of roughly the
right kind, not a good one. `burn_seeds` draws single burns at random (a
direction spread evenly over the sphere, a size spread evenly in its
logarithm, a wait before the burn), flies each through the propagator and
keeps those that reach the goal. From all that arrive it picks the ones
farthest apart in flight time and direction, so the starts differ. Where a
constraint leaves almost no single burn standing, the seeds are flown without
it (`seed_problem`) and the solver puts it back.

**A hop** (`hop_guess`) stretches the flight time, slides the thrust history
earlier or later, and adds a smooth pulse of thrust at a random time in a
random direction, each of relative size `hop_size`. The states are left as
they are; the local solver makes the disturbed trajectory obey the dynamics
again.

**Which answers are the same.** Two answers count as one local optimum when
their costs agree to a part in a thousand and their flight times and paths to
two parts in a hundred. Only answers that converge and pass the feasibility
report are counted.

## Pitfalls

- *A search proves nothing.* Finding nothing cheaper means that none of the
  stated solves did better. The result states its budget and how often it
  reached each answer so that the claim can be weighed: a local answer found
  twelve times in fifteen is on firmer ground than one found once.
- *A start that fails is not evidence.* A solve that does not converge, or
  converges to something that does not fly, says the solver could not finish
  from there, not that nothing cheaper lies that way. Long flights are where
  this bites: the cheap, slow routes are the ones collocation refines worst.
- *A flight is not an answer, but it is a bound.* A solve stopped by its
  time limit can hold a trajectory that flies. It is not counted among the
  answers, and it is reported beside them (`cheapest_flown`), because a
  flight that exists is an upper bound on the least cost.
- *Cheaper in what was minimized.* The search compares the problem's own
  cost. Another measure of the same answers can rank them differently: on the
  reference escape an answer with more per-axis effort has less Euclidean
  delta-v.
- *The same seed, the same search, up to the clock.* Every random draw comes
  from one seeded generator. A solve cut short by its time limit can end
  differently on a slower machine, so the limits are part of the budget.
- *A direct answer is not the least there is.* The search looks among
  answers the local solver can reach from its starts. The cheapest routes of
  all, a small push and a long coast, are of another kind, so the result
  carries the low-energy baseline beside it: the smallest single burn of a
  scan that reaches the goal by coasting, or the statement that none does.

Reference: D. J. Wales and J. P. K. Doye, "Global optimization by
basin-hopping and the lowest energy structures of Lennard-Jones clusters
containing up to 110 atoms", *J. Phys. Chem. A* 101 (1997), 5111-5116, for
basin hopping: the cost surface seen through the local solve becomes a
staircase of basins. The monotonic variant is usually credited to R. H. Leary,
"Global optimization on funneling landscapes", *J. Global Optimization* 18
(2000), 367-383. Both citations were checked against their publishers'
records; the full texts were not read here.

## The reference escape, searched

The gate for this piece asks whether a global search on the reference escape
finds a lower delta-v than the local answer, or shows there is none nearby.
The answer depends on the keep-out sphere, so the search was run with it and
without it. Every run below used seed 0 on four cores of one machine; the
budget is stated with each.

### With the sphere: none found

The reference case: a thruster on each axis at 1 mm/s^2, the 62,112 km sphere
in force, per-axis effort minimized. With the sphere no single burn survives
(the halo itself dips inside it a day and a half after apolune), so the seeds
were flown without the sphere and the solver put it back. Budget: 16 starts
and 8 hops, 240 s a solve; 25 solves in 29 minutes.

| Answer | Per-axis effort, m/s | Delta-v, m/s | Days | Found |
| --- | --- | --- | --- | --- |
| The local answer | 336.91 | 264.57 | 42.5 | 8 times |
| 2 | 363.59 | 260.19 | 90.7 | 5 times |
| 3 | 453.52 | 396.38 | 91.7 | once |
| 4 | 538.98 | 455.68 | 120.0 | once |

Fifteen of the 25 solves converged to an answer that flies, and they are four
distinct answers. The local answer is the cheapest and the one found most
often: three of the six starts that converged came back to it, and so did
all four hops from it. The four hops from the second answer came back to the
second answer. Of the ten solves not counted, four ran out of time on flights
of 90 to 120 days, one ran out of iterations, three were infeasible from
their start, and two converged to trajectories that do not fly.

So with the sphere the search shows no cheaper answer nearby, in what was
minimized. One thing it does show: the second answer has more per-axis
effort and less Euclidean delta-v, 260.2 m/s against 264.6. A vehicle that
pays per axis has no use for it, and one engine that pays for the magnitude
is a different problem, searched next.

**The low-energy baseline with the sphere: there is none.** No single burn of
0.5 to 50 m/s, along or against the velocity at eight times, reaches the goal
by coasting within 120 days (112 tried). The sphere shuts the low-energy
route, as the [escape page](escape.md) finds by other means.

### One engine and instant burns, with the sphere: none found

The floor for a direct exit: one engine, burns that act in an instant, the
delta-v itself minimized. Budget: 8 starts and 6 hops, 150 s a solve; 15
solves in 12 minutes, each by Radau collocation on 30 intervals.

| Answer | Delta-v, m/s | Days | Found |
| --- | --- | --- | --- |
| The local answer | 163.59 | 37.5 | 10 times |
| 2 | 196.21 | 116.4 | once |

Eleven of the 15 converged and fly; ten of them are the local answer,
163.6 m/s, including all six hops. No cheaper answer was found.

### Without the sphere: far cheaper answers, of another kind

Without the sphere the picture changes. One engine with instant burns, the
delta-v minimized, no price on flight time, and multiple shooting as the
local solver, since these flights are too sensitive for collocation. The
local answer is the direct exit, refined from a 250 m/s burn at apolune.
Budget: 8 starts and 4 hops, 300 s a solve; 13 solves in 58 minutes.

| Answer | Delta-v, m/s | Days | Found |
| --- | --- | --- | --- |
| Cheapest found | 11.90 | 55.9 | 3 times |
| The local answer, a direct exit | 148.01 | 62.8 | once |

The search finds an answer 92 percent cheaper than the local one: one start
and two hops from it converge to 11.9 m/s in 56 days, each a local optimum of
the shooting problem that passes the feasibility report. Seven more starts
ran into the 300 s limit while still improving, on trajectories of 0.4 to
27 m/s; they are not counted, because a solve that has not finished is not
an answer. They say where the floor is heading, and it is where the
[scan and the departure map](guide.md) already put it: 0.5 m/s in 94 days by
the scan, and millimetres per second by the manifold for those who can wait
longer. Shooting solves on these flights take minutes each, and a larger
time limit a solve would let more of them finish.

So the direct answer without the sphere is not the minimum, and the search
says so on its own, from random single burns.

### What this says about the gate

With the keep-out sphere, the search shows there is no cheaper answer nearby:
40 local solves on two versions of the problem found six distinct answers,
and in both the local answer is the cheapest and the most often found.
Without the sphere it finds a lower delta-v, 11.9 m/s against 148.0, and the
answers it is heading for are the low-energy kind that the scan and the
departure map already point to. Both statements are about the solves made,
not proofs.

One pattern runs through all three: a hop of the default size returns to the
answer it left. Sixteen of the eighteen hops did, the other two did not
finish, and none found a new answer.
The new answers all came from fresh starts. On these problems the basins are
wide and far apart, which is the case multi-start suits and basin hopping
does not; the hops are kept because they are cheap where a solve is quick,
and because other problems have their answers closer together.

## An evolutionary hybrid: tried on paper, not built

The plan allowed for a third strategy: evolve a population of seeds (burn
time, direction and size) by differential evolution, score each by flying it,
and hand the fittest to the local solver. It was left out, for a reason the
runs above show. Seeds are not what limits the search: a few hundred random
burns give dozens that arrive, in a minute, and they already spread over
flight times from 36 to 120 days. What limits it is the local solve on the
long ones, which runs out of time or ends on something that does not fly. An
evolved seed is still one burn and a coast, and it lands in the same solver.
The step that would add something is a local solver that holds up on long
flights; multiple shooting is one, and it is what the search without the
sphere uses.

## Settings

| Call | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `global_search` | `local` | solved from `burn_coast_guess` | The local answer to beat |
| | `starts` | 8 | Random seeds to solve from, or the starting trajectories themselves |
| | `hops`, `patience`, `hop_size` | 8, 4, 0.1 | Solves spent hopping, hops from one answer before moving on, and the size of the first hop |
| | `seed` | 0 | Seed of every random draw |
| | `solver` | `solve` | The local solve: a problem, a start and a time limit. Pass a wrapper of `solve_shooting` for long flights |
| | `seed_problem`, `seed_settings` | the problem, none | Where the seeds are flown, and settings for `burn_seeds` |
| | `baseline` | on | Scan for the low-energy baseline, or one found already |
| | `solve_seconds`, `max_seconds`, `progress` | 120, none, none | Limit on each solve, on the whole search, and progress reports |
| | `cost_rtol`, `shape_tol`, `gain_tol` | 1e-3, 2e-2, 1e-4 | When two answers are the same, and when one is cheaper |
| `burn_seeds` | `delta_v`, `waits` | from the thrust and the flight time | Range of burn sizes and of burn times |
| | `max_trials`, `spread` | 50 a seed, on | Burns flown, and whether to pick seeds that differ |
| `hop_guess` | `size` | 0.1 | Relative size of the disturbance |
| `low_energy_baseline` | `delta_vs`, `waits` | 0.5 to 50 m/s, 8 times | Burns to try, along and against the velocity |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `global_search(problem)` | A `SearchResult`: `best`, `local`, `improved`, `gain`, `verdict`, `basins`, `runs`, `cheapest_flown`, `baseline`, `rows()`, `basin_rows()`, `summary()`, `complete` | One local solve per start and per hop: 12 to 30 minutes for 15 to 25 collocation solves on the reference escape, an hour for 13 by shooting. Takes `max_seconds` and `progress` |
| `search_result.rows` | One dictionary per solve: `run`, `kind`, `hopped_from`, `converged`, `flies`, `basin`, `cost_ms` (the cost, its key ending in its unit), `delta_v_ms`, `flight_days`, `time_s`, `status` | Instant |
| `search_result.basin_rows` | One dictionary per distinct answer, cheapest first: `basin`, `cost_ms`, `delta_v_ms`, `flight_days`, `found`, `first_run`, `is_local_answer` | Instant |
| `search_result.summary` | `solves`, `converged_and_fly`, `distinct_answers`, `local_cost_ms`, `best_cost_ms`, `worst_cost_ms`, `local_delta_v_ms`, `best_delta_v_ms`, `best_flight_days`, `improved`, `gain_percent`, `cheapest_flown_cost_ms`, `cheapest_flown_converged`, `baseline`, `seed`, `budget`, `complete`, `time_s`, `verdict` | Instant |
| `low_energy_baseline(problem)` | A `Baseline`: `found`, `delta_v_ms`, `flight_days`, `label`, `summary()` | 0.25 s a burn that coasts the whole flight: 10 to 30 s. Takes `max_seconds` and `progress` |
| `burn_seeds(problem, count)` | A list of `Guess` | 0.1 s a trial, 50 trials a seed |
| `hop_guess(solution, rng)` | A `Guess` | Instant |
