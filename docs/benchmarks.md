# Benchmarks

A solver earns its place by scoring on shared problems with published answers.
The benchmark suite poses textbook optimal control problems through the same
`Problem` every orbit problem uses, solves them with the same transcriptions,
checks every answer with the feasibility and Pontryagin reports, and sets the
answer beside the published value. The orbit problems the engine already
solves are rows too, scored against the values these docs state, so a change
that moves an answer shows.

```python
from orbitect.benchmarks import run_all, run_benchmark

result = run_benchmark("bryson_denham")
print(result.verdict)
print(f"{result.value:.7f} against {result.benchmark.published}")

run = run_all(["brachistochrone", "goddard"])
print(run)
```

## What a benchmark measures

A benchmark is a problem, one quantity of its answer (the least cost, a final
altitude, a delta-v), a published value of that quantity and where the value
comes from. The row reports

$$
\varepsilon = \frac{J_\text{ours}}{J_\text{published}} - 1,
$$

and agrees when $|\varepsilon - \varepsilon_0| \le \tau$, with $\tau$ the
row's tolerance and $\varepsilon_0$ an offset expected by design (zero except
for the spiral, scored against a formula it does not reach). A row passes when
the solve succeeds, the value agrees, and both reports pass.

**Why a published value is not enough.** Agreement in the cost says the solver
found a trajectory as cheap as the published one. It does not say the
trajectory can be flown, or that it is a local optimum rather than a lucky
point. The feasibility report flies the control through the propagator and
checks every limit; the Pontryagin report checks the necessary conditions
for an optimum from the solver's own multipliers. A row needs all three.

**Pitfalls.**

- *A discretized cost can be below the true optimum.* Collocation enforces the
  dynamics only at its nodes, so a coarse mesh can report a cost the real
  system cannot achieve. The feasibility report catches a trajectory that does
  not fly; the mesh refinement makes the gap small. The brachistochrone shows
  the effect in the other direction: its speed grows like the square root of
  time from rest, which costs collocation its high order near the start, and
  100 intervals leave the time 2e-5 above the cycloid's.
- *A published value has its own error.* Where a closed form exists the suite
  uses it, and where a value is quoted it says from where. The hypersensitive
  problem's published 3.3620559 is 3e-7 below its closed-form limit, 3.3620569,
  which our solves reproduce to 4e-9.
- *Tolerances are not all equal.* Textbook rows are held to a few parts in a
  million where the answer is exact, and orbit rows to the digits the docs
  state.

Reference: J. T. Betts, *Practical Methods for Optimal Control and Estimation
Using Nonlinear Programming*, 2nd ed., SIAM, 2010, on transcription, mesh
refinement and the test problems this field shares.

## The problems

**Bryson-Denham.** A cart on a line, $\ddot x = u$, from $x = 0, \dot x = 1$ to
$x = 0, \dot x = -1$ in unit time, minimizing $\tfrac12 \int u^2 \, dt$ with
$x \le l$. Below $l = 1/6$ the path rides the limit for a while and the least
cost is $4 / (9 l)$: 4 for the textbook $l = 1/9$. Between 1/6 and 1/4 it
touches at mid-flight, and above 1/4 it never reaches it and the cost is 2.
`bryson_denham_cost(l)` gives all three, and the solves reproduce each.
Sources: A. E. Bryson, W. F. Denham and S. E. Dreyfus, "Optimal programming
problems with inequality constraints I", *AIAA Journal* 1 (1963); A. E. Bryson
and Y.-C. Ho, *Applied Optimal Control*, 1975, chapter 3, on state variable
inequality constraints.

**Brachistochrone.** A bead slides without friction from rest at the origin
to $(1, 0.6)$, $y$ downward, with $g = 1$, in least time. The control is the
direction of travel as a unit vector $u$, with $\dot x = v u_1$,
$\dot y = v u_2$ and $\dot v = g u_2$, so the dynamics are linear in the
control as the Pontryagin report needs, and the limit $|u| \le 1$ is met with
equality at the optimum. The answer is the cycloid through the end point,
$T = \varphi \sqrt{R / g}$ with $(\varphi - \sin\varphi)/(1 - \cos\varphi) = x_f / y_f$
and $R = y_f / (1 - \cos\varphi)$: 1.7732125.

**Goddard rocket.** A rocket going straight up through drag and inverse-square
gravity, maximizing its final altitude, in the scaled form of the COPS
benchmark set: launch radius, launch mass and surface gravity are the units,
$\dot h = v$, $\dot v = (T - D)/m - 1/h^2$, $\dot m = -T / c$, with
$D = D_c v^2 e^{-h_c (h - 1)}$, $c = 1/2$, $D_c = 310$, $h_c = 500$,
$0 \le T \le 3.5$ and a final mass of 0.6. Its thrust is full, then on a
singular arc strictly between off and full, then off. The published final
altitude is 1.01283, from the results of the COPS benchmark set (E. D. Dolan,
J. J. Moré and T. S. Munson, *Benchmarking Optimization Software with COPS
3.0*, Argonne National Laboratory, 2004), read from the COPS pages; the report
itself was not read here.

**Hypersensitive.** $\dot x = -x^3 + u$ from $x = 1$ to $x = 1.5$ over a fixed
10,000 time units, minimizing $\tfrac12 \int (x^2 + u^2)\, dt$. The answer
falls to zero within a few time units, rests there, and climbs back in the
last few: two boundary layers, each 0.01% of the flight. A uniform mesh cannot
resolve them, so the first mesh is graded towards both ends. The published
value, 3.3620559, is the one quoted for GPOPS-II and CGPOPS in M. A. Agamawi
and A. V. Rao, "CGPOPS: a C++ software for solving multiple-phase optimal
control problems using adaptive Gaussian quadrature collocation and sparse
nonlinear programming", arXiv:1905.11898, seen through a search result; the
paper itself could not be read from here. The closed form below confirms it
independently.
The problem is A. V. Rao and K. D. Mease's (2000). It has a closed-form
limit as the flight time grows, from the Hamilton-Jacobi-Bellman equation of
each layer:

$$
J_\infty = \int_0^{x_0} \left(-s^3 + s\sqrt{s^4 + 1}\right) ds
         + \int_0^{x_f} \left(s^3 + s\sqrt{s^4 + 1}\right) ds = 3.3620569,
$$

which `hypersensitive_limit()` gives. With the ends swapped, from 1.5 to 1,
the same formula gives 1.3308: the hard way is uphill at the end.

The running cost here depends on the state, which a `Problem` does not take
directly, so it is carried as a second state with
$\dot q = \tfrac12 (x^2 + u^2)$ and $q(t_f)$ is minimized. The dynamics then
hold a square of the control. The Pontryagin report covers that case: the
part of the Hamiltonian that depends on the control is a parabola, as for the
energy cost, with the costate of $q$ as its weight. The same equation that
gives the limit gives the costate at each end, $\sqrt2 - 1$ at the start and
$-7.068$ at the end, and the report's prices match both.

**Betts's low-thrust orbit transfer.** Not posed yet. Its statement and
published answer are in Betts's book, and neither the book nor a copy of the
problem could be read from here. Rather than pose it from memory, the row is left out until
the source is in hand.

**Orbit rows.** Low Earth orbit (200 km up) to geostationary with instant
burns against Hohmann's closed form; the fastest spiral at 28 mm/s^2 against
Edelbaum's formula, which the [circular transfers page](earth.md) states it is
5.5% above, with the costate equation held to a thousandth as that page does;
the escape from the L2 halo with a thruster per axis, with the vehicle's
mass, and with one engine and instant burns, against the values on the
[problems page](problems.md); and the 56-day low-energy departure refined by
multiple shooting, at the other end of the trade, against the same page. Its
answer is a shooting solution. Its costates are read from the multipliers of
the conditions that make its arcs join (see the [guide](guide.md)), so the
Pontryagin report covers it too. The row holds the costate equation to 5e-3
and the end condition to 5e-4 in place of 1e-6: the shooting solve stops when
its first-order conditions hold to a part in a thousand, and the multipliers
are no better than the answer they are fitted to.

## The board

The table below is the benchmark board: a stored run of the whole suite,
kept in `docs/data/benchmarks.json` and turned into this table by the docs
build, so it can be read without solving anything. `tools/refresh_benchmarks.py`
runs the suite and writes a new one; it is refreshed when an answer or a
problem changes, and the line under the table says when and where it ran.
`load_board(path)` reads it back as plain data.

Two things to keep in mind when reading it. The values are what the code
gave on the day it ran, so a board older than a change to the solver says
nothing about that change; the test suite, which solves the quick rows on
every pull request, is what keeps the code honest. And the times are one
machine's wall clock, useful for comparing rows with each other, not
packages with each other.

```{include} _generated/benchmark_board.md
```

Every row agrees with its published value, flies and passes the Pontryagin
report, the row solved by multiple shooting included. The gate asks for every
textbook problem at its published answer with both reports passed; one thing
keeps it open: Betts's transfer, which is not posed.

## PSOPT, left out for now

The plan is to run PSOPT, an open optimal control package, on the same
problems as an outside check, the way GMAT checks the propagator: optional,
never required, never forked. PSOPT has a Python interface: its user manual
(V. M. Becerra, October 2026, sections 11.1 to 11.3) describes a pybind11
driver and a code generator that traces a problem written in CasADi to C++ and
compiles it with CppAD, so it can take the same symbolic dynamics the engine
uses. What it lacks is a packaged build. It is installed from a source
checkout, either with CMake (`-DPSOPT_PYTHON=ON`) or with `pip install ./python`
through scikit-build-core, and both need a C++ toolchain. Checked on
December 3, 2026, it is on neither public registry:

- The name `psopt` on PyPI belongs to a different project, a particle swarm
  optimizer (version 0.1.2), not the optimal control package.
- conda-forge's linux-64 channel has no package named `psopt`.

The rule for this cross-check is that it installs from a public registry
without building C++ by hand, so it is not part of the suite and not run in CI.
It stays an optional cross-check for a later piece: the suite is ready for it,
since a cross-check needs only a solver function per benchmark that returns
the quantity the row compares.

## Settings

| Call | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `run_benchmark`, `run_all` | `method` | each problem's own | Transcription for every collocation solve: `"hermite_simpson"`, `"radau"` or `"birkhoff"` |
| | `max_seconds`, `progress` | none | Time limit, checked at every mesh pass, and progress reports |
| `run_benchmark` | `reports` | on | Run both reports on the answer |
| `run_all` | `names` | all | Which benchmarks, in order |
| | `slow` | on | Include the rows that take more than about fifteen seconds |
| `Benchmark` | `tolerance` | 1e-4 | Largest relative gap that still agrees |
| | `expected_offset` | 0 | Gap expected by design |
| | `pontryagin_options` | none | Report settings a row needs, as the docs state them |
| `bryson_denham` | `limit` | 1/9 | The largest allowed position |
| `brachistochrone` | `x_end`, `y_end`, `gravity` | 1, 0.6, 1 | End point, `y` downward |
| `goddard` | `thrust_ratio`, `drag_scale`, `density_scale`, `final_mass` | 3.5, 620, 500, 0.6 | COPS's constants |
| `hypersensitive` | `final_time`, `start`, `end` | 10,000, 1, 1.5 | The flight and its ends |
| `save_board` | `version` | empty | Package version recorded with the run |
| `EquationModel` | `position_dim` | half the state | Leading state components that are positions, for the reports' tolerances |

Any other system can be posed the same way: write its equations on scalar
components for an `EquationModel`, which takes its Jacobians from CasADi, and
hand it to a `Problem`.

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `run_benchmark(name)` | A `BenchmarkResult`: `value`, `relative_error`, `agrees`, `feasibility`, `pontryagin`, `passed`, `verdict`, `row()`, `solution` | 0.1 s to 2 minutes by problem. Takes `max_seconds` and `progress` |
| `run_all()` | A `BenchmarkRun`: `results`, `rows()`, `summary()`, `passed`, `skipped`, `complete` | 4 minutes for all ten, 2 s with `slow=False`. Takes `max_seconds` and `progress` |
| `benchmark_run.rows` | One dictionary per problem: `name`, `problem`, `quantity`, `unit`, `published_value`, `our_value`, `relative_error`, `expected_offset`, `tolerance`, `agrees`, `feasibility`, `pontryagin`, `pontryagin_note`, `pontryagin_settings`, `passed`, `method`, `mesh_intervals`, `time_s`, `kind`, `end`, `mass`, `source`, `status` | Instant |
| `benchmark_run.summary` | `run`, `passed`, `agree`, `pontryagin_not_covered`, `skipped`, `complete`, `all_passed`, `time_s` | Instant |
| `load_board(path)` | A `Board`, the stored run: `rows()` with the same keys as a run's rows less `pontryagin_settings` and `status`, and `summary()` with `run_date`, `machine`, `version`, `run`, `passed`, `agree`, `complete`, `time_s` | Instant |

`feasibility` and `pontryagin` are `"pass"`, `"fail"`, `"not run"` or, for
the Pontryagin report, `"not covered"`, with the reason in `pontryagin_note`.
The values are in the row's `unit`, which is empty for the textbook problems.
