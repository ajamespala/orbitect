# Bigger problems: phases, chosen constants, budgets and scaling

The [guide](guide.md) poses one flight with one vehicle and asks for the
cheapest way to fly it. A mission design question is often larger: *which*
engine, within *what* budget, in *how many* stages. This page adds the pieces
that turn the one into the other, each with the theory in a few lines and an
example that runs.

This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/bigger_problems.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/bigger_problems.ipynb)).

| You want | Use |
| --- | --- |
| The solver to choose a thrust level, an exhaust velocity or a date | A constant or a clock carried as a state: `Extended`, with start bounds on the problem |
| To minimize propellant itself, or any quantity known at the end | `Cost.END` with an `EndCost` |
| A limit on a total over the flight: engine-on time, time inside a region | A `Total` in `Extended`, limited with `state_limit` |
| A whole number of something | `Problem(whole=...)` and `solve_whole` |
| A burn, a coast and another engine; a dropped stage; a waypoint | `Phases` and `solve_phases` |
| A problem far from unit size to solve without hand tuning | `scaling="auto"`, the default |

Everything here is solved by the same three transcriptions and checked by the
same two reports as a plain problem.

## Constants the solver chooses

**The idea.** A constant $c$ that the solver should choose (a thrust level, an
exhaust velocity, a power) is carried as one more state that never changes and
whose starting value is free between two bounds:

$$
\dot c = 0, \qquad c_{lo} \le c(t_0) \le c_{hi} .
$$

The dynamics read $c$ like any other state, so the propagator, every
transcription and both reports need no new machinery. The theory comes out of
the ordinary conditions. The costate of $c$ obeys $\dot\lambda_c = -\partial H
/ \partial c$, and because both ends of $c$ are free it is zero at both, which
is the classic condition for an optimal parameter:

$$
\int_{t_0}^{t_f} \frac{\partial H}{\partial c}\, dt = 0 .
$$

If $c$ ends on a bound instead, the bound's multiplier is what loosening it
would save, and the Pontryagin report prices it.

**A cost at the end.** With a constant in play the usual fuel costs stop
measuring propellant: a throttle integrated over time is not thrust. So the
cost becomes a function of the final state, $J = \phi(x(t_f))$, with
`Cost.END`. For propellant it is minus the final mass. Its only trace in the
theory is at the end, where the costate must equal $\partial \phi / \partial
x$ plus the pull of any end conditions.

**Pitfalls.** A constant with nothing to trade against runs to a bound: more
thrust at the same exhaust velocity is never worse, so "choose the thrust"
alone has no interior answer. A real trade ties two things together, as power
does below. A flight that ends in a coast can coast on for nothing, and a
cost at the end does not by itself say when to stop: bound the flight time, or
give the cost a small price on time with `EndCost(time_price=...)`. Near the optimum the
cost is flat in the constant: here one percent in exhaust velocity moves the
propellant by a part in 100,000, so the propellant is known far better than
the constant.

Reference: Bryson and Ho, *Applied Optimal Control* (1975), sections 2.7 and 3.5.

**Example: the exhaust velocity of an engine at fixed power.** An electric
engine with a fixed jet power $P$ can run at a high exhaust velocity $v_e$ and
a low thrust, or the reverse: thrust is $2P / v_e$. A vehicle climbs from a
circular orbit of 1.1 Earth radii to one a fifth wider in a little over a
quarter turn. A low exhaust velocity burns too much propellant for the push it
gives; a high one has too little thrust to arrive in time. Units are the
Earth's canonical ones (its radius, and the time unit that makes its
gravitational parameter one).

```python
import math

import numpy as np

from orbitect.core.bodies import EARTH
from orbitect.models.extended import Extended, Total
from orbitect.models.thrust import ThrustWithMass
from orbitect.models.two_body import TwoBody
from orbitect.optimize import Cost, EndCost, Guess, Problem, solve, state_limit
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

POWER = 0.2  # jet power per unit of initial mass, canonical units
RADIUS, WIDER, TURN = 1.1, 1.2, 0.5 * math.pi
SPEED = 1.0 / math.sqrt(RADIUS)
DURATION = 1.15 * TURN * RADIUS / SPEED

vehicle = Extended(
    # The exhaust velocity is a setting of the inner model, so the model is
    # built from the constant.
    build=lambda c: ThrustWithMass(TwoBody(1.0), c["Exhaust velocity"]),
    constants={"Exhaust velocity": 2.0},
    # The control is a throttle between 0 and 1; this is the thrust at full throttle.
    control_factor=lambda c: 2.0 * POWER / c["Exhaust velocity"],
    # The throttle, added up: the time the engine runs.
    totals=(
        Total(
            "Engine-on time",
            lambda t, x, u, paid, c: paid * c["Exhaust velocity"] / (2.0 * POWER),
            unit="h",
            factor=EARTH.TU_s / 3600.0,
        ),
    ),
)
n = vehicle.state_dim
low, high = np.full(n, np.nan), np.full(n, np.nan)
chosen = vehicle.index("Exhaust velocity")
low[chosen], high[chosen] = 0.5, 6.0
end = np.full(n, np.nan)
end[:6] = [0.0, WIDER * RADIUS, 0.0, -SPEED / math.sqrt(WIDER), 0.0, 0.0]

sizing = Problem(
    model=vehicle,
    x0=vehicle.start([RADIUS, 0.0, 0.0, 0.0, SPEED, 0.0, 1.0]),
    cost=Cost.END,
    end_cost=EndCost("Propellant", lambda x: -x[6], "of the initial mass"),
    control_lower=[-1.0] * 3,
    control_upper=[1.0] * 3,
    control_norm_max=1.0,
    tf_bounds=(DURATION, DURATION),
    xf=end,
    start_lower=low,
    start_upper=high,
    scales=EARTH,
)

# A guess that turns with the orbit and widens steadily, at half throttle.
t = np.linspace(0.0, DURATION, 31)
angle = TURN * t / DURATION
r = RADIUS * (1.0 + (WIDER - 1.0) * t / DURATION)
x = np.tile(sizing.x0, (t.size, 1))
x[:, 0], x[:, 1] = r * np.cos(angle), r * np.sin(angle)
x[:, 3], x[:, 4] = -np.sin(angle) / np.sqrt(r), np.cos(angle) / np.sqrt(r)
guess = Guess(t, x, 0.3 * np.column_stack([-np.sin(angle), np.cos(angle), 0.0 * t]))

best = solve(sizing, guess, mesh=30)
exhaust_kms = best.x[0, chosen] * EARTH.VU_kms
print(f"exhaust velocity {exhaust_kms:.1f} km/s, propellant {best.propellant_fraction:.2%}")
print(feasibility_report(best).passed, pontryagin_report(best).passed)
```

The solver settles on 15.8 km/s and spends 13.50% of the initial mass. Fixing
the exhaust velocity a tenth lower or 4% higher and solving again spends more
both times, 13.76% and 13.55%, which is the check that the choice is an optimum
and not an accident. The Pontryagin report has two rows for the constant, `Exhaust
velocity: lowest allowed` and `highest allowed`, both priced at zero because
the answer is on neither.

## Sizing an engine

**The idea.** A free solve finds a local optimum. When the propellant as a
function of the constant has more than one valley, as it does on a flight in
three-body dynamics where a different engine changes the shape of the whole
trajectory, one free solve can settle in the wrong valley or leave a good one.
`size_constant` makes the choice in three steps, each an ordinary solve of the
same problem with different bounds on the constant:

1. Solve at a few fixed levels $c_1 < c_2 < \dots < c_n$.
2. Take the best level $c_k$ and solve with the constant free in
   $[c_{k-1}, c_{k+1}]$, starting from the answer at $c_k$. If that fails, or
   ends spending more than at $c_k$, halve the bracket about $c_k$ and try again.
3. Solve at fixed levels $c^*(1 \mp \delta)$ either side of the choice $c^*$.

The choice passes when both sides spend more and no fixed level spends less:

$$
m_p(c^*) < m_p\big(c^*(1 \pm \delta)\big), \qquad m_p(c^*) \le \min_i m_p(c_i) .
$$

That is the discrete form of the condition for an optimal parameter,
$\int \partial H / \partial c \, dt = 0$ with the second derivative
positive, checked on the flown answers rather than on the solver's word.

**Pitfalls.** Every solve after the first levels starts warm, from the earlier
answer on its own mesh, with multipliers the solver estimates for it rather
than zero. A cold start from the same
point is not the same: the interior-point solver sets its multipliers to zero,
starts with a large barrier and pushes the iterate off its bounds, and on the
reference escape that throws a free solve started at the 3,300 m/s answer
(102.55 kg) out of its valley to 107.6 kg at the top of its bracket, where it
converges; such answers pass both reports. The warm start from the same point descends
to 102.35 kg in three seconds. A level whose engine is too weak to make the
flight in the time allowed has no answer; it is reported as not converged,
not dropped. A seed that cannot be built for a level falls back to the
nearest converged level's answer, warm.

Reference: Betts, *Practical Methods for Optimal Control and Estimation Using
Nonlinear Programming* (2010), section 1.11 on warm starts of interior-point
methods.

**On the reference escape.** The departure from the L2 halo with the keepout
sphere, for the reference vehicle with an engine of fixed jet power: 1 mm/s^2 on
each axis at 3,000 m/s, so the thrust falls as the exhaust velocity rises, 45
days allowed. This example takes a minute, so the docs build shows it without
running it; `tests/design/test_engine_sizing.py` runs the same call.

```{code-block} python
from orbitect.apps.sizing import escape_sizing_problem, escape_sizing_seed, size_constant
from orbitect.core import units

TO_ND = float(units.velocity_to_nd(1e-3))  # m/s to Earth-Moon units

problem = escape_sizing_problem(exhaust_velocity_range_ms=(2000.0, 6000.0))
trade = size_constant(
    problem,
    "Exhaust velocity",
    [v * TO_ND for v in (2700.0, 3300.0, 4000.0)],
    escape_sizing_seed(problem),
    unit="m/s",
    factor=1.0 / TO_ND,
    initial_mass_kg=1000.0,
)
print(trade.summary()["chosen"], trade.summary()["propellant_kg"], trade.summary()["check"])
```

| Solve | Exhaust velocity | Propellant | Flight |
| --- | --- | --- | --- |
| Fixed level | 2,700 m/s | 105.65 kg | 42.8 days |
| Fixed level | 3,300 m/s | 102.55 kg | 43.1 days |
| Fixed level (from the 3,300 answer) | 4,000 m/s | 106.16 kg | 45.0 days |
| Free, between 3,150 and 3,475 m/s | 3,193 m/s | 102.35 kg | 42.9 days |
| Fixed, 3% below | 3,098 m/s | 102.48 kg | 42.8 days |
| Fixed, 3% above | 3,289 m/s | 102.51 kg | 43.1 days |

The choice is confirmed on both sides and both reports pass on it. It takes
about a minute. The burn-then-coast seed has no answer at 4,000 m/s, where the
thrust is too low for it, so that level starts from the 3,300 m/s answer. The
curve is flat near its least: 3% either side costs 0.13 and 0.16 kg.

Against the low-energy baseline: with the keepout sphere there is no
low-energy way off this halo at all (none of 224 small-burn candidates
arrives, and the whole unstable manifold enters the sphere within a day and a
half; see the [escape page](escape.md)), so about 102 kg is the price of the
rule for this engine. Without the sphere a burn of 0.5 m/s and months of
coasting leave for 0.17 kg. Sizing without the sphere is not done yet: like
every no-sphere direct exit with the vehicle's mass, the fixed levels do not
converge (the 2,700 m/s level ran 20 minutes from the keepout answer and
stopped at the time limit, reported as not converged and the trade as not
complete).

## Totals and budgets

**The idea.** A limit on a total over the flight,

$$
\int_{t_0}^{t_f} r(t, x, u)\, dt \le B,
$$

becomes an ordinary end condition once the total is a state: $\dot q = r$,
$q(t_0) = 0$, $q(t_f) \le B$. Nothing depends on $q$, so its costate is
constant along the flight, and that constant is the budget's price: what one
more unit of $B$ would save. A budget with room to spare has price zero and
changes nothing.

Totals worth having: engine-on time (the throttle, added up), time spent inside
a region (a smooth step of the distance, from
[`orbitect.models.smooth`](fidelity.md)), energy drawn, radiation dose. The
propellant budget needs no total at all: the mass is already a state, and a
limit on the final mass is the tank.

**Pitfalls.** The rate must be smooth. To stay inside what the Pontryagin
report covers it must also be linear in the thrust and in the thrust paid for,
as the throttle is. One square is covered, for a model without a mass: half
the thrust squared, weighing every direction alike, which is how a running
cost that depends on the state is carried (see the hypersensitive problem on
the [benchmarks page](benchmarks.md)). A total that nothing limits and
nothing minimizes only adds unknowns.

Reference: Bryson and Ho, *Applied Optimal Control* (1975), section 3.3.

**Example: a limit on engine-on time.** The free answer above runs its engine
for 0.30 of the flight's 0.47 hours. Allowed 80% of that, the solver picks a
lower exhaust velocity for more thrust, 14.0 km/s, and pays in propellant,
13.84% against 13.50%:

```python
free_hours = best.measures()["total: Engine-on time [h]"]
budget = 0.8 * best.end_state[vehicle.index("Engine-on time")]
limited = solve(
    sizing.replace(terminal=(state_limit(vehicle, "Engine-on time", upper=budget),)),
    guess,
    mesh=30,
)
report = pontryagin_report(limited)
price = report.price("Engine-on time")
print(f"{free_hours:.1f} h free; limited: propellant {limited.propellant_fraction:.2%}")
print(f"an hour more would save {price.value:.4f} {price.unit}")
```

The same flight run with and without the budget is the price of the rule, in
the form the roadmap asks of every constraint.

## A clock: choosing the date of departure

With a model that depends on time (the Sun's angle in the bicircular model, an
ephemeris), the date of departure matters. `Extended(model=..., clock=True)`
carries the time as a last state, $\dot\tau = 1$, and evaluates the inner
model at it. The date of departure is then $\tau(t_0)$: a start value like any
other, fixed by default and free between start bounds when the solver should
choose it. Its optimality condition is the same transversality row as for a
constant. For leaving a periodic orbit at a free point, `departure_window`
(see the [guide](guide.md)) stays the tool: it slides the start along the
unpowered path, which a free clock alone does not.

## Whole numbers

**The idea.** How many engines, how many stages: a constant that must be a
whole number. A gradient method cannot step between whole numbers, so the
problem is first solved with the value allowed to be real (the *relaxed*
problem). If the answer is whole, it is done. If it is 2.4, the true optimum
has the value at most 2 or at least 3, and both smaller problems are solved
in turn. This is branch and bound. A relaxed answer is never dearer than any
whole answer within the same bounds, so a branch whose relaxed cost is no
better than the best whole answer so far is dropped unsolved.

**Pitfalls.** Each solve is local, so the bound that drops a branch is the
solver's and not a proof. Narrow start bounds keep the search short.

Reference: Land and Doig, "An automatic method of solving discrete programming
problems", *Econometrica* 28 (1960).

Mark the components with `whole` and call `solve_whole` in place of `solve`:

```python
from orbitect.optimize import solve_whole

# Exhaust velocity in whole canonical units only: 1 or 2 (7.9 or 15.8 km/s).
low[chosen], high[chosen] = 1.0, 2.0
stepped = sizing.replace(whole=(chosen,), start_lower=low, start_upper=high)
search = solve_whole(stepped, guess, 30)
print(search.summary()["values"], [row["kept"] for row in search.rows()])
```

`search.solution` is an ordinary solution for both reports; `search.relaxed`
is the real-valued answer, and the difference in cost is what whole numbers
cost.

## Engines that only switch

**The idea.** Many engines cannot throttle: they are on or off, or have a few
fixed steps. The thrust is $u = \omega(t)\, T\, d$ with a direction $d$ and a
level $\omega$ that takes only a few values. A gradient method cannot choose
between values at every instant, so the problem is solved in three steps.

1. *Relax.* Let the level be anything between the lowest and the highest,
   $\alpha(t) \in [0, 1]$. The dynamics are linear in the level, so this is an
   ordinary problem, and its optimum is a lower bound on every switched answer.
   The bound is the exact relaxed optimum's. The solved one is a local
   optimum on a mesh, where the thrust ramps over an interval at each switch,
   so a switched answer can come out below it by that mesh's error: about
   0.02 percent on the reference escape.
2. *Round.* On a grid of cells of length $h_k$, with $a_k$ the relaxed level
   averaged over cell $k$, sum-up rounding switches on when the thrust owed so
   far exceeds half a cell:

   $$
   \omega_k = 1 \quad \text{if} \quad
   \sum_{j \le k} a_j h_j - \sum_{j < k} \omega_j h_j \ge \tfrac12 h_k ,
   \qquad \text{else } 0 .
   $$

   The integral of $\omega - \alpha$ then never exceeds one cell, so on a finer
   grid the switched flight tends to the relaxed one.
3. *Time the switches.* Rounding fixes the order of the levels. Each stretch
   at one level then becomes a phase whose length the solver chooses, with the
   thrust held at that level (`control_norm_min` equal to `control_norm_max`)
   and only its direction free.

**Pitfalls.** The bound is approached only when the cost is linear in the
level too: delta-v, propellant or time. Thrust energy is not and is refused.
A fuel optimum is nearly always on-or-off already, so rounding changes nothing
and the third step only confirms the switching times. Rounding matters where
the relaxed answer throttles, as under a constraint that holds the thrust back.
There the switched engine pulses, more often on a finer grid, and the engine's
own shortest pulse is what says when to stop refining. One engine that can
point anywhere is covered, not a thruster per axis.

Reference: Sager, Bock and Diehl, "The integer approximation error in
mixed-integer optimal control", *Mathematical Programming* 133 (2012).

The climb above on an engine that is on or off, at a fixed exhaust velocity:

```python
from orbitect.optimize import solve_switching
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report

THRUST = 0.2  # with the engine on, per unit of initial mass, canonical units
on_or_off = Problem(
    model=ThrustWithMass(TwoBody(1.0), 2.0, "single"),
    x0=[RADIUS, 0.0, 0.0, 0.0, SPEED, 0.0, 1.0],
    cost=Cost.DELTA_V,
    control_lower=[-THRUST] * 3,
    control_upper=[THRUST] * 3,
    control_norm_max=THRUST,
    tf_bounds=(DURATION, DURATION),
    xf=[0.0, WIDER * RADIUS, 0.0, -SPEED / math.sqrt(WIDER), 0.0, 0.0, np.nan],
    scales=EARTH,
)
push = 0.3 * THRUST * np.column_stack([-np.sin(angle), np.cos(angle), 0.0 * t])
answer = solve_switching(on_or_off, Guess(t, x[:, :7], push), 30, levels=(0.0, 1.0), cells=30)
summary = answer.summary()
print(summary["levels"], f"{summary['switching_gap']:.1e}")
print(
    phased_feasibility_report(answer.switched).passed,
    phased_pontryagin_report(answer.switched).passed,
)
```

It prints the levels 1, 0, 1: a burn, a coast and a burn, 13.50% of the mass
either way. The throttled answer already switched, so the gap is a few parts
in a hundred thousand, the difference between a ramp over one mesh interval
and a clean switch. `answer.relaxed` is an ordinary solution and
`answer.switched` an ordinary phased one, for the reports of each kind.

Rounding does real work where the throttled answer holds the thrust back. The
example in the tests crosses a plane against gravity inside a thin band of
height, on an engine of twice the weight. Throttled, the engine runs at about
half. On or off, it pulses:

| Rounding grid | Phases | Cost over the relaxed bound |
| --- | --- | --- |
| 20 cells | 19 | 0.012 percent |
| 40 cells | 35 | 0.002 percent |

Both pass the feasibility and Pontryagin reports, with and without the
vehicle's mass. On the reference escape with one engine the relaxed answer
already switches, and the switched solve returns the same cost.

| Setting | Default | Meaning |
| --- | --- | --- |
| `levels` | `(0.0, 1.0)` | The engine's throttle steps as fractions of `control_norm_max` |
| `cells` | 60 | Cells of the uniform grid the throttle is rounded on |
| `phase_mesh` | 8 | Starting mesh intervals of each phase of the switched solve |
| `min_duration` (`switching_phases`) | a tenth of a cell | Shortest length a phase may shrink to |
| `control_norm_min` (`Problem`) | None | Lowest thrust magnitude at every instant, for one engine |

## Several phases

**The idea.** A flight is often several problems end to end: a chemical burn,
a coast, an electric burn; one model near the Earth and another near the Moon;
a stage that is dropped. Each stretch is a *phase*, an ordinary `Problem` with
its own model, vehicle, cost and limits. Phases are joined by *linkage
conditions*: where and when one ends, the next begins,

$$
x^{(k+1)}(t_0^{(k+1)}) = L_k\big(x^{(k)}(t_f^{(k)})\big), \qquad
t_0^{(k+1)} = t_f^{(k)} .
$$

$L_k$ is the identity when two phases share a state and any map when they do
not: dropping a tank lowers the mass, a change of model may add or remove
states. The solver chooses every phase at once, junctions included, and
minimizes the sum of the phases' costs.

At a junction the costate carries across through the link, $\lambda^- =
(\partial L_k / \partial x)^T \lambda^+$, unchanged for a plain continuation.
Where the time of the junction is free, the Hamiltonian is the same on both
sides. A condition imposed at a junction, such as passing a point, is an
ordinary terminal constraint of the earlier phase; it makes the costate step
there by its multiplier times its gradient, and it has a price like any other
limit. That is how a condition at an interior time is posed.

A budget shared between phases is a state carried through the links. The mass
is the usual one: two engines draw on one tank because the mass at the end of
one burn is the mass at the start of the next, and a limit on the final mass
limits them together.

**Pitfalls.** Each phase needs its own guess, and the guesses should meet at
the junctions. A phase's `tf_bounds` limit its own duration, counted from its
own `t0`; `Phases(total_time=...)` limits the whole flight. A phase that can
shrink to nothing gives the solver a flat direction, so bound each duration
away from zero. When the cost is a function of the final state, the earlier
phases minimize `end_cost.later()`, which adds nothing and keeps the unit.

References: Betts, *Practical Methods for Optimal Control and Estimation Using
Nonlinear Programming*, 2nd ed. (2010), section 4.7; Bryson and Ho, *Applied
Optimal Control* (1975), section 3.7.

**Example: a chemical burn, a coast and an electric burn on one tank.** The
same climb, with a chemical engine (3.2 km/s, strong) for the first phase and
an electric one (19.8 km/s, weak) for the last:

```python
from orbitect.optimize import Phases, solve_phases
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report

propellant = EndCost("Propellant", lambda x: -x[6], "of the initial mass")


def phase(begin, finish, exhaust, limit, last=False):
    """One stretch of the flight, with its engine and a guess along the same path."""
    s = np.linspace(begin, finish, 13)
    turn, radius = TURN * s, RADIUS * (1.0 + (WIDER - 1.0) * s)
    path = np.column_stack(
        [
            radius * np.cos(turn),
            radius * np.sin(turn),
            0.0 * s,
            -np.sin(turn) / np.sqrt(radius),
            np.cos(turn) / np.sqrt(radius),
            0.0 * s,
            np.ones(s.size),
        ]
    )
    along = np.column_stack([-np.sin(turn), np.cos(turn), 0.0 * s])
    problem = Problem(
        model=ThrustWithMass(TwoBody(1.0), exhaust),
        x0=path[0],
        cost=Cost.END,
        end_cost=propellant if last else propellant.later(),
        control_lower=[-limit] * 3,
        control_upper=[limit] * 3,
        control_norm_max=limit if limit > 0.0 else None,
        # Each phase's own duration, kept away from zero.
        tf_bounds=(0.02 * DURATION, DURATION),
        xf=np.append(end[:6], np.nan) if last else None,
        scales=EARTH,
    )
    return problem, Guess(s * DURATION, path, 0.5 * limit * along)


parts = [
    phase(0.0, 0.2, exhaust=0.4, limit=0.6),
    phase(0.2, 0.3, exhaust=0.4, limit=0.0),  # a coast: no thrust allowed
    phase(0.3, 1.0, exhaust=2.5, limit=0.12, last=True),
]
flight = Phases(
    tuple(problem for problem, _ in parts),
    names=("Chemical burn", "Coast", "Electric burn"),
    total_time=(DURATION, DURATION),
)
staged = solve_phases(flight, [start for _, start in parts], 10)
summary = staged.summary()
print(f"propellant {summary['propellant_fraction']:.1%}")
print([f"{phase['name']}: {phase['flight_days'] * 24:.2f} h" for phase in summary["phases"]])
print(phased_feasibility_report(staged).passed, phased_pontryagin_report(staged).passed)
```

The answer spends 23.4% of the initial mass, and it is instructive: the coast
shrinks to its shortest allowed and the electric engine runs for 0.44 of the
flight's 0.47 hours. On a climb this short the weak engine needs all the time it can
get, and the chemical burn only makes up what it cannot do. The feasibility
report flies the three phases as one flight, each from where the flown one
before it ended, so an error cannot hide at a junction.

The guess matters here. It gives the coast a tenth of the flight; from a
guess that coasts for half of it, the solver settles on a second answer that
spends 29.2%, with a long coast and a short electric burn, and both reports
pass it too. Each is a local optimum, and the reports check an answer, not
that no better one exists. A guess shaped like the answer you expect, or a
few different guesses, is the defense.

**On the reference escape.** The departure from the L2 halo with the keepout
sphere, for the reference vehicle carrying its mass (1,000 kg, 1 mm/s^2 on
each axis at 3,000 m/s), as one problem and as three phases:

| Posed as | Propellant | Flight | Checks |
| --- | --- | --- | --- |
| One problem | 102.89 kg | 42.7 days | Both reports pass |
| A burn, a coast, a burn, one engine | 102.90 kg | 42.6 days | Both reports pass, in every phase and at both junctions |
| A chemical burn, a coast, an electric engine (20,000 m/s, a fifth of the thrust), one 150 kg tank | 99.48 kg: 96.14 chemical, 3.34 electric | 2.0, 0.5 and 38.7 days | Both reports pass; the tank has room and costs nothing |

The strong engine does what has to be done at once, before the halo carries
the vehicle into the keepout sphere, and the weak one trims the long way out
for 3.4 kg less in all. The phases' fuel costs are weighted by one over their
exhaust velocities (`Phases(weights=...)`), so that their sum is the
propellant of the whole flight whatever the engines.

A phase's own `propellant_fraction` in `summary()["phases"]` is of the mass
that phase started with: the electric phase spends 3.7 kg per 1,000 kg of the
904 kg it starts with, which is 3.34 kg of the flight's 1,000. Its
`flight_propellant_fraction` is the share of the flight's starting mass, and
those add up to the flight's `propellant_fraction`.

## Scaling

**The idea.** A solver takes steps in all its unknowns at once and judges
progress by one tolerance. If positions are thousands and thrusts are
millionths, as in kilometres and seconds, the same step is nothing to one and
enormous to the other. Scaling divides each unknown by its typical size, so
all of them are near one:

$$
\hat w = w / s_w, \qquad \hat g = g / s_g, \qquad \hat J = J / s_J .
$$

The problem and its answer are unchanged. Multipliers come back in the
problem's own units ($\lambda = \hat\lambda\, s_J / s_g$), so the costates and
both reports are too.

`scaling="auto"`, the default, reads the sizes from the bounds and the guess:
positions share the largest distance along the guess and velocities their
largest speed, so the geometry is not distorted; any other state takes its
start bounds or its largest value; the control its largest bound; the time
the guess's duration. Each constraint and the cost are then divided by their
largest derivative at the guess. A size between 0.01 and 100 is left at
exactly one, so a problem already near unit size, which is every problem in
Earth-Moon units so far, is solved exactly as before.

**Pitfalls.** Sizes come from the guess, so a guess that is wrong by orders of
magnitude scales badly. A size is a hint, not a bound. Scaling cures bad units,
not a badly posed problem.

Reference: Betts (2010), section 4.8.

```python
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import auto_scaling

# The same climb with thrust energy as the cost, in kilometres and seconds.
km, s = EARTH.LU_km, EARTH.TU_s
state_units = np.array([km, km, km, km / s, km / s, km / s])
in_km = Problem(
    model=AccelerationControl(TwoBody(EARTH.mu_km3s2)),
    x0=sizing.x0[:6] * state_units,
    cost=Cost.CONTROL_ENERGY,
    control_lower=[-5e-3] * 3,
    control_upper=[5e-3] * 3,
    tf_bounds=(DURATION * s, DURATION * s),
    xf=end[:6] * state_units,
)
km_guess = Guess(t * s, x[:, :6] * state_units, np.zeros((t.size, 3)))
print(auto_scaling(in_km, km_guess).summary())
print(solve(in_km, km_guess, mesh=30).success)
```

## Settings

Every choice on this page is a named setting with a default.

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `Extended` | `model` or `build` | one is required | The inner dynamics, or a function that builds them from the constants |
| | `constants` | none | Name and nominal value of each constant the solver may choose |
| | `totals` | none | `Total(name, rate, unit, factor)` for each quantity added up |
| | `clock` | `False` | Carry the time as a state |
| | `control_factor` | none | What the control is multiplied by, as a function of the constants; makes the control a throttle |
| `Problem` | `start_lower`, `start_upper` | all fixed | Bounds on the start values the solver may choose; NaN keeps a component at `x0` |
| | `whole` | none | Start values that must be whole numbers |
| | `end_cost` | none | The `EndCost` that `Cost.END` minimizes |
| `EndCost` | `time_price` | 0 | A small price on flight time added to what is minimized, for a flight that ends in a coast |
| `state_limit` | `lower`, `upper` | no limit | Bounds on a named total or constant |
| | `tolerance` | 1e-6 | Allowed violation when the flown flight is checked |
| `Phases` | `links` | continuity | A `Link` per junction; its `function` maps an end state to the next start |
| | `names` | "Phase 1", ... | A label per phase |
| | `total_time` | no limit | Lowest and highest time for the whole flight |
| | `weights` | 1 each | What each phase's cost counts for in the sum minimized; one over each exhaust velocity makes fuel costs add up to propellant |
| `solve`, `solve_on_mesh`, `solve_phases` | `scaling` | `"auto"` | `"auto"`, a `Scaling` (a list of them for phases) or `None` |
| `Scaling` | `state`, `control`, `time` | 1 | Typical sizes |
| | `rows` | `True` | Also scale constraints and cost from derivatives at the guess |
| | `band` | (0.01, 100) | Sizes inside it are left at one |
| `solve_phases` | `meshes` | 30 intervals | A mesh per phase, or one number for all |
| | `mesh_tol`, `switch_resolution`, `max_refinements`, `max_intervals` | as `solve` | Mesh refinement, phase by phase |
| | `max_seconds`, `progress` | none | Time limit and progress reports |
| `size_constant` | `levels` | required | Fixed values to solve at first, at least two |
| | `confirm_step` | 0.03 | The confirming solves sit this fraction below and above the choice |
| | `narrowings` | 3 | Times to halve the bracket if the free solve fails or climbs |
| | `mesh`, `method` | 30, `"radau"` | First mesh and transcription of the seeded solves; later ones start on the earlier answer's mesh |
| | `unit`, `factor`, `initial_mass_kg` | none, 1, none | How the constant and the propellant are reported |
| | `max_seconds`, `progress` | none | Time limit, which reaches into each solve, and progress after each solve |
| `escape_sizing_problem` | `exhaust_velocity_range_ms` | (2,000, 6,000) | Range the solver may choose from |
| | `reference_exhaust_velocity_ms`, `a_max_ms2` | 3,000, 0.001 | The thrust per unit of initial mass on each axis at that exhaust velocity; fixes the jet power |
| | `max_days` | 45 | Longest flight |
| `solve_whole` | `whole_tol` | 1e-6 | How near a whole number counts as one |
| | `max_problems` | 50 | Most problems to solve |
| | `max_seconds`, `progress` | none | Time limit, which reaches into each solve, and progress |

## What the reports add

| Report | New row | Says |
| --- | --- | --- |
| Feasibility | Values chosen at the start: smallest margin to their bounds | The chosen constants are within their bounds |
| | Endpoint error, *name* | The flown total, constant or clock ends where the solver's does |
| | *Phase*: Initial state error | For a later phase: the gap between where the flown flight arrived and where the solver starts the phase |
| Pontryagin | Transversality: values chosen at the start | A chosen value is worth nothing more at the margin, unless it is on a bound |
| | Junction *A* to *B*: step in the Hamiltonian | The junction is timed where moving it would not pay |
| Prices | *Name*: lowest allowed, highest allowed | What loosening a constant's bound would save |
| | *Total's name* | What one more unit of the budget would save |

The costate convention is the project's one: the costate is the gradient of
the remaining optimal cost, and the optimal control minimizes the Hamiltonian. Constants, totals, the clock and every phase
follow it.

## For the front end

Each call is plain and returns plain data; keys that hold a physical quantity
end in their unit.

| Call | Returns | Time |
| --- | --- | --- |
| `Extended(model, constants, totals, clock)` | A model with extra states: `state_names`, `index(name)`, `start(x0)`, `factor(x)` | Instant |
| `state_limit(model, name)` | A `Constraint` on a named total or constant, for `terminal` or `path` | Instant |
| `auto_scaling(problem, guess)` | A `Scaling`: `state`, `control`, `time`, `trivial`, `summary()` | Instant |
| `solve_phases(phases, guesses)` | A `PhasedSolution`: `solutions` (one `Solution` per phase), `success`, `cost`, `summary()`, `rows()`, `as_guess()` | 0.5 to 5 s for the examples here. Takes `max_seconds` and `progress` |
| `solve_phases_on_mesh(phases, guesses)` | The same, on fixed meshes | A fraction of the above |
| `phased_feasibility_report(solution)` | A `PhasedReport`: `passed`, `rows()`, `summary()`, `reports` (one per phase) | 0.3 s a phase |
| `phased_pontryagin_report(solution)` | A `PhasedReport` with `prices`, `price(name)` and `junctions` | 0.5 s a phase |
| `size_constant(problem, constant, levels, seed)` | A `SizingTrade`: `levels`, `free`, `best_fixed`, `confirmed`, `on_edge`, `complete`, `summary()`, `rows()` | One solve per level and three more: about a minute on the escape. Takes `max_seconds` and `progress` |
| `escape_sizing_problem()` | The reference escape with the exhaust velocity free, as a `Problem` | Instant |
| `escape_sizing_seed(problem)` | A seed for each fixed level | Instant to build; each seed a fraction of a second |
| `solve_whole(problem, guess)` | A `WholeSolution`: `solution`, `relaxed`, `success`, `complete`, `rows()`, `summary()` | A few solves: 4 to 10 s here. Takes `max_seconds` and `progress` |
| `solve_switching(problem, guess)` | A `SwitchedSolution`: `relaxed` (a `Solution`), `switched` (a `PhasedSolution`, or None if the time ran out first), `levels`, `success`, `gap`, `summary()`, `rows()` | The relaxed solve and a phased one: 10 s for the hover, two minutes for the escape. Takes `max_seconds` and `progress` |
| `switching_phases(solution)` | The rounded stretches as `Phases`, a guess for each and each one's level, to solve with `solve_phases` | Instant |
| `sum_up_rounding(shares, durations)` | The mode chosen for each cell | Instant |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `solution.summary()` with an `Extended` model | As in the [guide](guide.md), and `constant: <name>` (nondimensional) and `total: <name> [unit]` for each. `minimized` is the end cost's name. `delta_v_ms` is of the thrust, not the throttle |
| `phased.summary()` | `converged`, `status`, `iterations`, `cost`, `flight_days`, `delta_v_ms`, `propellant_fraction` (when the phases carry mass) and `phases`: each phase's own summary with its `name` and, when every phase carries mass, `flight_propellant_fraction`, its share of the flight's starting mass |
| `phased.rows()` | Each phase's rows in order, with `phase` and `t_days` counted from the start of the flight |
| `phased_report.summary()` | `passed`, `verdict`, `checks`, `phases` (each phase's own report summary) and, for Pontryagin, `prices` |
| `whole.summary()` | `found`, `complete`, `problems_solved`, `relaxed_cost`, `cost`, `rounding_cost`, `values`, `solution` |
| `switched.summary()` | `converged`, `relaxed_cost`, `relaxed` (that solution's summary) and, once rounded, `switched_cost`, `switching_gap` (a fraction), `switches`, `levels` (one per phase) and `switched` (the phased summary) |
| `switched.rows()` | The switched flight's rows, as `phased.rows()` |
| `whole.rows()` | One per problem solved: `bounds`, `cost`, `values`, `kept` (`whole`, `split`, `dearer` or `failed`) |
| `scaling.summary()` | `state`, `control`, `time`, `rows` |
| `trade.summary()` | `constant`, `unit`, `chosen`, `bracket_low`, `bracket_high`, `propellant_fraction`, `propellant_kg`, `best_fixed`, `best_fixed_propellant_fraction`, `best_fixed_propellant_kg`, `confirmed`, `on_edge`, `complete`, `check` ("pass" or "fail") |
| `trade.rows()` | One per solve: `role` (`level`, `free`, `below` or `above`), `value`, `unit`, `converged`, `propellant_fraction`, `propellant_kg`, `flight_days`, `seeded_from` |

## Known limits

- Every solve is local, and so is each branch of a whole-number search.
- Burns that act in an instant cannot be combined with `Extended`: a constant
  or a total has no place in a state that only jumps.
- Multiple shooting takes a model with extra states, free start values and a
  cost at the end (see the [transfers page](transfers.md)), but not phases.
  Under a cost at the end it settles more slowly than under the delta-v
  cost. The indirect solver takes a model with extra states, but not free
  start values, a cost at the end or phases.
- `solve_whole` takes one problem, not phases.
- `solve_switching` takes one problem, not phases, one engine, and a cost
  that is linear in the throttle. It solves by collocation, so flights too
  long and sensitive for collocation are out of its reach. No shortest pulse
  is enforced beyond `min_duration`.
- `size_constant` chooses one constant. On the escape without the keepout
  sphere its fixed levels do not converge, as no direct exit with the
  vehicle's mass has there.
- A total's rate must be linear in the thrust for the Pontryagin report to
  apply, or add to that only a square of the thrust that weighs every
  direction alike, on a model without a mass; the feasibility report has no
  such limit.
- Phases share one transcription and one tolerance. Refinement is phase by
  phase, with no refinement of where the junctions fall beyond the solver's
  own choice of their times.
- The check on the Hamiltonian at a junction is derived and tested for models
  that do not depend on time.
