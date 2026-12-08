# Robust plans

An optimal trajectory meets its goal with nothing to spare. That is what
optimal means, and it is also why the first thing that goes wrong breaks it:
an engine 1 percent weak, a start an hour late, an outage of a few hours. A
robust plan is one thrust history that still arrives across a stated spread of
such errors. This page finds one, sets it beside the plan it started from, and
shows what the robustness costs.

```python
from orbitect.optimize.robust import Uncertainty, solve_robust
from orbitect.verify.benchmarks import escape_problem

problem = escape_problem()
spread = Uncertainty.from_units(thrust_percent=1.0, pointing_deg=0.5, delay_hours=1.0)
result = solve_robust(problem, spread, seed=0)
print(result)
print(result.certificate)
```

## The idea

**One plan, many cases.** Take a set of cases $s = 1, \dots, S$. Every case
flies the same commanded control $u(t)$, each sees it through its own errors,
and each must keep every limit:

$$
\min_{u,\, t_f}\ \rho(J_1, \dots, J_S)
\quad \text{subject to} \quad
\dot x_s = f\bigl(t,\ x_s,\ w_s(t)\, G_s\, u\bigr), \quad
g(x_s(t)) \ge 0, \quad h(x_s(t_f)) \ge 0 \quad \text{for every } s .
$$

$G_s$ is a fixed matrix: the thrust delivered per unit commanded, turned by
the pointing error. $w_s(t)$ is zero while that case's engine is out and one
otherwise. A late start is a different starting state: on an unpowered path,
starting the same plan later is starting it from further along the path.

In code the cases are stacked into one model (`Cases`): its state is a copy of
the vehicle's state for each case, and its control is the one commanded
control. That stack is a model like any other, linear in the control wherever
the vehicle's own model is. So the same `Problem`, every transcription, the
propagator, the feasibility report and the Pontryagin report take it
unchanged, and the price table gains a row per case: which case's arrival
binds, and what it costs.

**Finding the cases that matter.** Hundreds of cases in one solve would be
slow, and almost all of them would be idle. So the cases are found, by flying
the plan through the propagator in the extreme cases of the spread (each
error at its largest, one at a time and in pairs) and in a batch of random
ones, and looking at which break a limit and by how much. Two stages use
what is found.

1. *Margins.* While a case breaks a limit, that limit is drawn in by the
   worst shortfall, with a fifth to spare, and the problem is solved again as
   planned against the tighter limit: a keepout sphere a little larger, a
   goal a little further. These are ordinary one-case solves, quick and
   steady, and they end at a plan that survives. It carries the margin
   everywhere, including where no case needs it.
2. *Cases.* The worst cases found on the way are then held together with the
   plan in one solve for all of them at once, with the limits as given,
   started from the margin plan so that every case begins inside its limits.
   Each case now needs only its own margin, where it needs it, and the cost
   comes down. The answer is flown again; a case that breaks it joins the
   others, and when the cases keep coming the limits of this solve are drawn
   in instead.

The cheaper of the two plans that survive is the answer, and the result says
which it is.

Why two stages and not the second alone: a plan that grazes a limit can be
thousands of tolerances inside it in a bad case. The reference escape passes
the keepout sphere at zero margin, and with the errors of the example above
its worst case is 2,900 km inside. A solve for all cases started from there
did not converge in a quarter of an hour; started from the margin plan it
begins feasible.

**The certificate.** The last plan and the nominal one are then flown in a
test set of their own: the plan itself, the extreme cases and fresh random
ones. Every flight goes through the propagator, with a pass or a fail on each
limit. The two columns side by side are the result: how many cases the
nominal plan survives, how many the robust plan does, and what the robust
plan costs when everything goes as planned.

**What to minimize.** With several cases there are several costs, and the
choice among them is the user's:

| `objective` | Minimizes | For |
| --- | --- | --- |
| `"nominal"` | The cost of the commanded control: the propellant if all goes as planned | The default. Robustness is bought as cheaply as the plan allows |
| `"average"` | The average propellant over the cases, $\bar p$ | A fleet, or a flight flown many times |
| `"spread"` | $\bar p + \kappa\, \sigma_p$, the average plus `spread_weight` standard deviations | A tank sized with a margin |
| `"worst"` | A smooth maximum, $\tfrac1\beta \log \tfrac1S \sum_s e^{\beta p_s}$ | The bad tail: the dearest cases decide |

The last three compare what each case spends, so they need a vehicle that
carries its mass. Without one every case spends the commanded amount times
its thrust factor, all four rank plans the same, and only `"nominal"` is
offered.

## Pitfalls

- *Open loop.* Nothing is corrected in flight: the plan is flown as written,
  whatever happens. That is the hardest version of the question and a
  pessimistic one. A real vehicle navigates and re-plans, and what this page
  prices is the upper end of what guidance would have to buy back.
- *A sample, not a proof.* The certificate says that none of the cases flown
  breaks the plan. The extreme cases are always among them, but the worst
  case of a nonlinear flight need not be a corner.
- *Sensitive flights cannot be made robust this way.* A low-energy route
  multiplies a deviation by thousands. No open-loop plan holds it across a
  1 percent thrust error, and the solve says so by not converging. Those
  routes need correction burns, which is station-keeping, not this page.
- *An exact target cannot be robust.* One plan cannot bring every case to the
  same final state, so the goal must be a region: terminal constraints with
  room in them.
- *An outage is smoothed.* The engine goes out and comes back over a tenth of
  the outage's length at each end (`ramp`), on a curve the optimizer can
  differentiate. It is exactly off in between. The certificate flies the same
  curve.
- *The plan does not react to an outage.* After the engine comes back the
  plan goes on as written; the missed thrust is not made up. A plan that
  survives an outage anywhere in its burn carries margin everywhere.
- *A plan learns the cases it is shown, and no others.* An outage can begin
  at any instant. Held to a handful of outages, the optimizer thrusts around
  exactly those and is broken by one a few minutes over. That is why the
  cases stage gives way to drawn-in limits when new cases keep appearing,
  and why on a pure outage problem the margin plan is usually the answer.

References: G. C. Calafiore and M. C. Campi, "The scenario approach to robust
control design", *IEEE Transactions on Automatic Control* 51 (2006), 742-753,
on designing against a set of sampled cases; A. Mutapcic and S. Boyd,
"Cutting-set methods for robust convex optimization with pessimizing
oracles", *Optimization Methods and Software* 24 (2009), 381-406, on adding
the worst case found and solving again. Both citations were checked against
the publishers' records; the papers themselves were not read here.

## The reference escape, made robust

The reference escape: the southern L2 halo's apolune, a thruster on each axis
at 1 mm/s^2, the 62,112 km keep-out sphere, per-axis effort minimized. Its
optimum passes the sphere at zero margin on day 4 and reaches 1.5 million km
at the last moment, so almost any error breaks it. The spread asked for: a
thrust level 1 percent off either way for the whole flight, pointing half a
degree off about any axis, and a start up to an hour late. Seed 0; every
flight below went through the propagator.

| | Nominal plan | Robust plan |
| --- | --- | --- |
| Per-axis effort (what was minimized) | 336.9 m/s | 361.0 m/s, 7.1% more |
| Delta-v | 264.6 m/s | 274.5 m/s |
| Flight time | 42.5 days | 46.7 days |
| Test cases that keep every limit | 5 of 112 | 112 of 112 |
| Closest pass of the sphere, worst case | 2,939 km inside | 256 km clear |
| Distance at the end, worst case | 26,409 km short | 1,059 km past |

The test set is the plan itself, 11 extreme cases and 100 random ones. The
nominal plan survives five of them. The robust plan survives all of them and
costs 24 m/s more in effort, 9.9 m/s in delta-v and four days.

**How it was found.** Two rounds of drawing the limits in, 9 s a solve: the
sphere by 3,440 km and the goal by 40,300 km, a fifth more than the worst
shortfalls seen. That plan survives. The second stage, the solve for the
worst cases at once with the limits as given, did not improve on it here:
with three cases it converged in six minutes to a plan that a fourth case
broke by 2,900 km, and with five cases it had not converged in fifteen
minutes. So the answer is the margin plan, and it is conservative: it keeps
256 km and 1,059 km in hand in the worst case flown, where an ideal robust
plan would keep none. On smaller problems the second stage does its job; on
a hilltop flight in the tests it brings the price down from 6.2 to 5.3
percent.

**With the vehicle's mass** (1,000 kg, 3,000 m/s exhaust velocity) the same
spread gives the same picture: 102.9 kg of propellant as planned, 109.4 kg
for the robust plan, 6.4 percent more, with 112 of 112 test cases against 5.

**An engine that drops out.** The spread is now one outage of a given length
that may begin at any time during the burn, and nothing else. The burn is at
full thrust for its first day and a half, which is where an outage hurts.

| Outage | Nominal plan survives | Robust plan | Price |
| --- | --- | --- | --- |
| 30 minutes | 52 of 117 cases | 117 of 117, 269.6 m/s in 43.6 days | 3.3% |
| 1 hour | 48 of 117 | 117 of 117, 274.6 m/s in 44.8 days | 6.7% |
| 3 hours | 48 of 117 | 106 of 117 at best, 310.5 m/s | not survivable |

A plan that does not react can absorb an hour's outage for 7 percent. It
cannot absorb three: an outage at the very start of the burn puts the vehicle
8,500 km inside the sphere, the engine is already at full thrust when the
push is needed, and drawing the sphere in further makes the problem
infeasible before the last cases clear it. That is a limit of open-loop
plans, not of this vehicle: a plan that restarts its burn after an outage
would do better, and that is guidance, a later piece of work.

**The low-energy baseline.** None of this applies to the cheap route. With
the sphere there is no low-energy way out of this orbit at all, and without
it the 0.5 m/s departures ride an instability that grows a deviation
tenfold every 24 days: a 1 percent error in a 0.5 m/s burn moves the vehicle
off its path a thousandfold within ten weeks. They are flown with correction
burns, not planned open loop, and their robustness is a station-keeping
question. The direct exit's 7 percent is the price of not navigating at all.

## How a spread of starts flows: state transition tensors

The scenarios above ask what happens to a plan in a handful of named cases.
A different question is what happens to a whole cloud of starts, such as the
navigation error at the moment of a burn. The state transition matrix
answers it to first order: a start displaced by $\delta x_0$ arrives
displaced by $\Phi\,\delta x_0$. On a flight that rides unstable dynamics
that stops being true quickly, and the next terms of the same expansion say
by how much:

$$
\delta x_i(t) = \Phi_{ia}\,\delta x_{0a}
 + \tfrac12 \Phi_{iab}\,\delta x_{0a}\,\delta x_{0b}
 + \tfrac16 \Phi_{iabc}\,\delta x_{0a}\,\delta x_{0b}\,\delta x_{0c} + \dots
$$

with sums over repeated indices. $\Phi_{iab}$ and $\Phi_{iabc}$ are the
second and third derivatives of the end state by the start state: the state
transition tensors. They are integrated beside the trajectory as the matrix
is. With $A = \partial f / \partial x$ and its derivatives $A_{ikl}$ and
$A_{iklm}$ along the reference,

$$
\dot\Phi_{ia} = A_{ik}\Phi_{ka}, \qquad
\dot\Phi_{iab} = A_{ik}\Phi_{kab} + A_{ikl}\,\Phi_{ka}\Phi_{lb},
$$

$$
\dot\Phi_{iabc} = A_{ik}\Phi_{kabc}
 + A_{ikl}\left(\Phi_{ka}\Phi_{lbc} + \Phi_{kb}\Phi_{lac} + \Phi_{kc}\Phi_{lab}\right)
 + A_{iklm}\,\Phi_{ka}\Phi_{lb}\Phi_{mc},
$$

from the identity and zeros. Each equation is linear in its own tensor and
driven by the ones below it. The derivatives of the dynamics come from the
model's own equations by automatic differentiation, and the tests compare
every tensor with central differences of the one below.

**A Gaussian cloud.** If the start is Gaussian about the reference with
covariance $P$, then to second order the cloud at the end has

$$
m_i = x_i(t) + \tfrac12 \Phi_{iab} P_{ab}, \qquad
P'_{ij} = \Phi_{ia} P_{ab} \Phi_{jb} + \tfrac12 \Phi_{iab} \Phi_{jcd} P_{ac} P_{bd} .
$$

The matrix alone keeps the mean on the reference and gives only the first
term of the covariance. The second-order terms are the bend of the flow: the
mean of the cloud leaves the reference trajectory, and the cloud is wider
than its linear image.

```python
import numpy as np

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.propagate import flow_expansion
from orbitect.verify.benchmarks import escape_problem

model = CR3BP(EARTH_MOON.mu)
start = escape_problem().x0[:6]  # on the reference halo, rotating frame
span = (0.0, float(units.days_to_nd(26.0)))  # a 26-day coast
flow = flow_expansion(model, start, span, order=2)

km = float(units.length_to_km(1.0))
off = np.array([40.0, -20.0, 12.0, 0.0, 0.0, 0.0]) / km
print(km * (flow.predict(off) - flow.xf)[:3])  # where a start 46 km off ends, in km

sigma = np.array([20.0 / km] * 3 + [2e-5 / float(units.velocity_to_kms(1.0))] * 3)
mean, covariance = flow.gaussian(np.diag(sigma**2))
print(km * np.linalg.norm((mean - flow.xf)[:3]))  # how far the cloud's mean has left
```

**Measured on the reference halo**, a 26-day coast of nearly two
revolutions, against the propagator:

| start displaced by | it ends displaced by | error of the matrix | second order | third order |
|---|---|---|---|---|
| 46 km | 565 km | 5.9 km | 0.13 km | 3 m |
| 460 km | 5,300 km | 500 km | 108 km | 22 km |
| 2,300 km | 24,600 km | 6,700 km | 8,800 km | 8,300 km |

Each order buys one more power of the displacement, until the displacement
is too large for any order: the last row is outside the expansion's reach
and adding terms makes it no better. For a navigation error of 20 km and
2 cm/s in each direction the cloud's mean ends 1.4 km off the reference and
its 330 km spread is the linear one to four digits, so on this orbit, over
this time, the matrix is enough for errors of that size. At ten times the
error the mean is 144 km off and the spread is 13 km wider than the linear
one. The second-order tensor takes 2 s to integrate here and the third 6 s,
against 0.7 s for the matrix.

**With thrust.** Give `control=` for a model with an engine and the tensors
are those of the flow under that thrust held constant, with the vehicle's
mass among the states when the model carries it. A plan of several arcs is
composed arc by arc.

**Pitfalls.**

- *A local expansion.* It is a Taylor series about one trajectory. Its reach
  shrinks as the flow stretches, and a close pass of the Moon shrinks it
  sharply. Check the size of the last term against the one before it, or a
  few propagated samples, before trusting it.
- *The cost grows fast.* The equations number $n^{k+1}$ at order $k$: 258
  at second order for six states, 1,554 at third. Third order with the mass
  as a seventh state is 2,800.
- *Tensors of the model, not of the world.* They say how the model's flow
  bends. What the model leaves out is a separate question, answered on the
  [higher fidelity page](fidelity.md).
- *Second-order statistics are not the whole cloud.* A mean and a covariance
  describe a bent cloud poorly once it is strongly curved. The scenarios
  above, or sampled starts, are the check.
- *Tolerances apply to every entry.* The integrator holds its relative
  tolerance on the state and on each tensor entry, so a third-order run is
  slower per step as well as larger.

Reference: R. S. Park and D. J. Scheeres, "Nonlinear mapping of Gaussian
statistics: theory and applications to spacecraft trajectory design",
*Journal of Guidance, Control, and Dynamics* 29(6) (2006), 1367-1375. The
citation was checked against the journal's record and two university
repository records; the equations here were derived from the chain rule and
checked numerically, not copied.

## Settings

| Call | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `Uncertainty` | `thrust`, `pointing`, `delay`, `outage` | 0 | Size of each error, nondimensional: a fraction, radians, time units. `Uncertainty.from_units` takes percent, degrees and hours |
| `solve_robust` | `objective` | `"nominal"` | What to minimize; see the table above |
| | `nominal`, `guess` | solved here | The plan as planned, or a start for it |
| | `cases` | none | Cases to hold the plan to from the first robust solve |
| | `max_rounds` | 6 | Most solves in each stage |
| | `max_cases`, `add` | 6, 3 | Most cases held in the solve for all cases at once (zero skips that stage), and most added in a round |
| | `slack` | 1.2 | A limit is drawn in by this many times the worst shortfall |
| | `search`, `test` | 48, 100 | Random cases flown each round, and in the certificate |
| | `seed` | 0 | Seed of every random draw |
| | `ramp` | 0.1 | Share of an outage over which the engine goes out and comes back |
| | `spread_weight`, `sharpness` | 1, 200 | $\kappa$ and $\beta$ of the objectives |
| | `solve_settings` | none | Settings for `solve`, such as `method` |
| | `solve_seconds`, `max_seconds`, `progress` | none | Time limit on each solve and on the whole, and progress reports |
| `robust_problem` | `cases`, `objective`, `margins` | | The stacked problem itself, to solve another way |
| `tightened` | `margins` | | A problem with some limits drawn in, by constraint name, in the units of the constraint's own function |
| `fly_case`, `certify` | `samples` | 4 | States looked at per mesh interval |
| `Case` | `thrust`, `pointing`, `delay`, `outage` | 1, none, 0, none | One case: thrust delivered per unit commanded, a small rotation, a late start, and when the engine is out and for how long |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `solve_robust(problem, uncertainty)` | A `RobustResult`: `nominal`, `plan`, `stacked`, `method`, `cases`, `margins`, `rounds`, `certificate`, `nominal_certificate`, `price`, `price_fraction`, `passed`, `rows()`, `summary()` | Two to ten margin solves of 10 s each on the reference escape, then 10 to 30 s for each batch of flights; the solve for all cases at once takes 6 minutes with three cases and more with more. Takes `max_seconds` and `progress` |
| `robust_result.summary` | `objective`, `method`, `passed`, `complete`, `cases_solved_for`, `limits_drawn_in`, `rounds`, `nominal_delta_v_ms`, `robust_delta_v_ms`, `nominal_flight_days`, `robust_flight_days`, `nominal_propellant_fraction`, `robust_propellant_fraction`, `price_percent`, `test_cases`, `robust_cases_passed`, `nominal_cases_passed`, `robust_worst_case`, `robust_smallest_margins`, `nominal_smallest_margins`, `time_s` | Instant |
| `robust_result.rows` | One dictionary per test case: `case`, `thrust_percent`, `pointing_deg`, `delay_nd`, `outage_start_nd`, `outage_length_nd`, `passed`, `violation`, `worst_limit`, `propellant_fraction`, a `margin: ...` entry per limit, `nominal_passed`, `nominal_violation` | Instant |
| `certify(problem, plan, cases)` | A `Certificate`: `flights`, `passed`, `failures`, `worst`, `rows()`, `summary()` | 0.3 s a case on the reference escape. Takes `max_seconds` and `progress` |
| `fly_case(problem, plan, case)` | A `CaseFlight`: `margins`, `violation`, `passed`, `worst`, `end`, `propellant_fraction`, `t`, `x`, `row()` | 0.3 s |
| `robust_problem(problem, cases)` | A `Problem` on the stacked model | Instant |
| `tightened(problem, margins)` | A `Problem` with those limits drawn in | Instant |
| `flow_expansion(model, x0, t_span)` | A `FlowExpansion`: `x0`, `xf`, `tensors`, `stm`, `order`, `predict(dx0)`, `gaussian(covariance)` | On a 26-day coast of six states: 0.7 s for the matrix, 2 s to second order, 6 s to third |
