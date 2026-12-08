# Departures and disposals

Leaving the Earth-Moon system from any orbit, at any thrust level, and making
sure the vehicle stays gone. The planner compares engines on the direct way
out, sets the low-energy way out beside them, and judges every ending as a
disposal.

This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/disposal.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/disposal.ipynb)).

## Judging a disposal

**The idea.** A disposal is judged two ways.

*A long coast in the best model available.* The end state is flown on with no
thrust, ten years by default, and must not come back within the distance of
L2 from the barycenter. With the Sun in the model the outcome depends on where
the Sun is, so a flight designed in the CR3BP is coasted with the real Sun at
eight angles, every 45 degrees (results nearly repeat every 180).

*The Sun-Earth Jacobi constant of the orbit it is left on.* Far from the Moon,
the bicircular model written about the Earth-Moon barycenter B is the
Sun-Earth restricted problem with the Earth and the Moon as one mass at B. In
a frame that turns with the Sun-B line at the Sun's mean motion $n_s$, about
the Sun-B barycenter G, both B and the Sun stand still. With $r$ and $v$ the
position and velocity in the Earth-Moon rotating frame, $r_s$ the Sun's
position there and $m_s$ its mass (Earth-Moon units: the Earth-Moon mass is
one),

$$
\rho = r - \frac{m_s}{1 + m_s}\, r_s, \qquad
w = v + (1 - n_s)\, \hat z \times r,
$$

$$
C_{SE} = \frac{1}{(n_s a_s)^2} \left( n_s^2 (\rho_x^2 + \rho_y^2)
    + \frac{2 m_s}{|r - r_s|} + \frac{2}{|r|} - |w|^2 \right).
$$

$\rho$ is the position from G and $w$ the velocity in the turning frame: the
Earth-Moon frame turns at one, the Sun-B frame at $n_s$, and B stands still in
both. Divided by $(n_s a_s)^2$ this is the Jacobi constant of the Sun-Earth
problem in its own units, with mass ratio $\mu_{SE} = 1/(1 + m_s) = 3.04
\times 10^{-6}$.

**Intuition.** Like the Earth-Moon constant, it fences off where a vehicle
can go. Above the value at the Sun-Earth L1 point, 3.000898, the necks at L1
and L2 about 1.5 million km out are both shut, and a vehicle outside the
Earth's region can never get back in. It is the right fence for a disposal
because it belongs to the Sun's own problem: the Sun cannot change it, which
is exactly what undid the Earth-Moon seal. Only the Moon changes it, and only
nearby.

**Checks in the tests.** With the Moon's mass set to zero the model is the
Sun-Earth problem exactly, and the constant is kept to $10^{-12}$ along a
260-day flight; with the real Moon it drifts by $10^{-6}$ a million km out. A
vehicle standing still at the Sun-Earth L1 or L2 point, at any Sun angle,
gives the gateway values to $10^{-9}$.

**Pitfalls.** A vehicle still near the Earth also has a high value, so the
fence counts only for an end state farther from B than the Sun-Earth L1
point. The constant is not exactly kept in the real system: the Moon, the
eccentricity of the Earth's orbit and the planets move it slowly, so a margin
of a few times $10^{-6}$ is thin. The coasts are the test; the gateway and the
Earth-Moon seal are reported beside them as the reasons to expect the result.
The Earth-Moon seal (a final Jacobi constant above L2's, `close_corridor`)
stays as a check and an optional constraint; with the Sun on it is no
guarantee (see the [fidelity page](fidelity.md)).

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body
Problem and Space Mission Design* (2011), chapters 2 and 3.

```python
import numpy as np

from orbitect.apps.disposal import judge_disposal, sun_earth_gateway
from orbitect.models.bcr4bp import BCR4BP

gateway = sun_earth_gateway(BCR4BP.from_system())
print(f"Sun-Earth L1 {gateway.jacobi_l1:.6f}, L2 {gateway.jacobi_l2:.6f}")

# Two million km out and moving away at 410 m/s, judged at eight Sun angles.
state = np.array([5.2, 0.0, 0.0, 0.4, 0.0, 0.0])
verdict = judge_disposal(0.0, state, days=365.25)
print(verdict.summary()["check"], verdict.summary()["lowest_gateway_margin"])
```

## Planning a departure

`plan_departure` takes any shipped orbit and a list of engines. For each engine
it optimizes the direct exit to 1.5 million km, starting every solve from one
seed (the escape with 1 mm/s^2 on each axis). Beside them a burn scan looks for
the low-energy way out: one small burn at 16 points around the orbit and up to
150 days of coasting. Every ending is then judged as above, with the real Sun at
eight angles.

```{code-block} python
from orbitect.apps.disposal import plan_departure

trade = plan_departure(orbit="halo_l2_southern", keepout_km=62112.0)
for row in trade.rows():
    print(row["name"], row["delta_v_ms"], row["propellant_kg"], row["check"], row["gateway_closed"])
```

This takes about two minutes, so the docs show it without running it;
`tests/design/test_disposal.py` runs the same call. On the reference halo, for
1,000 kg at 3,000 m/s:

| Way out | Delta-v | Propellant | Flight | Ten-year coasts, 8 Sun angles | Sun-Earth gateway |
| --- | --- | --- | --- | --- | --- |
| With the keepout sphere: instant burns, one engine | 163.6 m/s | 53.1 kg | 37.5 days | all stay away | open at every angle, by 1.9e-4 to 4.2e-4 |
| With the sphere: one engine of 2 mm/s^2, carrying its mass | 192.8 m/s | 64.3 kg | 38.6 days | all stay away | open, by 1.4e-4 to 4.3e-4 |
| With the sphere: the same engine, mass not carried | 200.4 m/s | 64.6 kg | 38.7 days | not judged | |
| With the sphere: low-energy | none: the halo enters the sphere within a day and a half of every departure | | | | |
| Without the sphere: low-energy, one burn and a coast | 0.5 m/s | 0.17 kg | 94 days | **comes back** within 62 days with the Sun at 135 and 315 degrees | open, by 0.8e-4 to 3.8e-4 |
| Without the sphere: direct exits | not settled: the instant-burn solve took 12 minutes and the low-thrust one did not finish in 16, as on the [escape page](escape.md) | | | | |

Without the sphere the low-energy way out is 300 times cheaper than the
cheapest direct exit, and it fails as a disposal: at two Sun angles in eight
the vehicle is back inside the distance of L2 two months after arriving. The
two are 180 degrees apart, as the Sun's tide repeats every half turn. A
direct exit pays for leaving fast; the low-energy one leaves slowly enough
for the Sun to turn it around. Judging that is what the coasts are for.

**What the gateway says.** Every ending is outside the Earth's region and
stays away for ten years at all eight Sun angles, and the gateway is open
behind every one of them. That is no accident. A vehicle leaves through the
neck at L1 or L2 only if its Sun-Earth constant is below the neck's value, so
any exit that coasts out has the gateway open behind it. Nor can it be shut
where these flights end: 1.5 million km out, even a vehicle brought to rest in
the Sun-Earth frame, which gives a point the highest value it can have, is at
or below the gateway in every direction. Farther out along the Sun-Earth line
it can be shut (at 5 million km, by 2.7e-3), but never 90 degrees from it,
where the Sun-Earth problem's own horseshoe region lies. So a disposal that
meets the gateway needs a second burn well beyond 1.5 million km, near the
Sun-Earth line. An open gateway means a return is possible, not that it
happens: these coasts show none within ten years, and returns through an open
neck in the Sun-Earth problem come on the scale of the Earth's synodic
resonances, decades.

## How small an engine can leave

**The idea.** Some flights cannot be flown below a certain thrust, however
long they are given. `least_thrust` finds that thrust: the thrust level
becomes a constant the solver chooses (see [bigger problems](problems.md)) and
is itself the cost. With $\kappa$ the largest thrust per unit of mass and a
throttle $|w| \le 1$,

$$
\min_{\kappa,\, w(\cdot)} \ \kappa \qquad \text{with} \qquad u = \kappa\, w ,
$$

under everything else in the problem: its dynamics, its ends, its path
constraints and its flight-time limit. The answer is an ordinary solution,
flown by the feasibility report and checked against Pontryagin's conditions,
where the condition on $\kappa$ says that the costates' pull on the thrust,
added up over the flight, balances the unit cost of the level.

**Pitfalls.** The level is found on a constant mass. With the mass in the
model the question goes wrong: propellant is free when only the thrust level
is minimized, so the best flight burns flat out all the way just to grow
lighter. On a constant mass the level is slightly on the safe side. The
answer is a local optimum from its seed; a route of another shape may need
less. And where the limit that sets the thrust is passed early, the flight
after it is one of many. The engine the problem is posed with does not have
to be able to fly it: the search starts at up to twice that engine's thrust
and doubles its top until the answer is inside, so a 0.245 N engine and a
1 N engine posed on the same flight arrive at the same level. The start
matters more: a start free to choose its point on the orbit, with 50 days
allowed, converges in about half a minute, where the marked start with 120
days allowed had not converged in four.

Reference: Bryson and Ho, *Applied Optimal Control* (1975), section 3.4.

```{code-block} python
from orbitect.apps.least_thrust import least_thrust
from orbitect.verify.benchmarks import escape_problem

problem = escape_problem(max_days=50.0, free_departure=True, single_thruster=True)
answer = least_thrust(problem, seed)  # seed: a solution of the problem as posed
print(answer.summary(mass_kg=1000.0)["least_thrust_n"])
```

The solve takes half a minute to three minutes from a converged escape, which
takes two itself, so the page shows it without running it;
`tests/design/test_least_thrust.py` runs it.

**Leaving the reference halo.** The halo is inside the 62,112 km keepout
sphere for all but 2.6 days of each revolution. A vehicle that leaves at the
first moment allowed must push itself clear of the sphere before the orbit
carries it back in. One engine, a free start, at most 50 days:

| Keepout sphere | Least thrust on 1,000 kg | Engine flat out for | Checks |
| --- | --- | --- | --- |
| 62,112 km | 0.526 N | 5.7 days | both pass |
| 55,000 km | 0.401 N | 6.5 days | both pass |
| 45,000 km | about 0.30 N | | not converged |
| 35,000 km | 0.235 N | 7.6 days | both pass |
| 25,000 km | 0.182 N | 7.7 days | both pass |

Allowing 120 days instead of 50 gives the same 0.526 N: the level is set in
the first week, and time does not buy it down. That is the price of the rule,
in newtons.

A typical Hall thruster gives 0.245 N. On 1,000 kg that is under half of what
the sphere demands, so this escape does not exist for it: no flight time,
departure point or starting guess will find one, and a solver that reports
"no trajectory found" is right. Three things would change the answer.

- *A lighter vehicle.* The level is per unit of mass: 0.245 N clears the
  sphere on 465 kg or less.
- *A smaller sphere.* 0.245 N on 1,000 kg is enough once the sphere is about
  36,000 km or smaller.
- *More thrust.* Just above the level the escape solves, started from the
  least-thrust flight: 0.6 N on 1,000 kg leaves for 181.2 m/s in 39.5 days,
  and with its mass in the model at 1,500 s for 12.2 kg; both pass both
  reports.

Without the sphere nothing sets a least thrust: the low-energy way out above
needs half a metre per second, and the same 0.245 N engine flies a 66-day
departure by multiple shooting for 2.8 m/s, 0.19 kg with its mass at 1,500 s,
with one arc of thrust at two fifths of what the engine has (flown and feasible;
stopped after three passes, still improving). The sphere is what turns a
question of patience into a question of thrust.

## Settings

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `least_thrust` | `mesh` | 60 | Starting mesh intervals |
| | `lowest` | 0.001 | Lower bound on the level, as a fraction of the problem's own thrust |
| | `highest`, `ceiling` | 2 and 32 | The level is searched up to `highest` times the problem's own thrust; while that is not enough the top doubles, up to `ceiling` times. At the ceiling the answer is marked `capped` |
| | `max_seconds`, `progress` | none | Time limit on the solve and its reports, and progress after each |
| `judge_disposal` | `model` | none | The model with the Sun the flight was designed in; without it the real Sun at each angle |
| | `sun_phases_deg` | every 45 degrees | The Sun's angles at the end of the flight to judge at |
| | `days` | 3,652.5 | Length of each coast: ten years |
| | `coast` | `True` | Fly the coasts; `False` gives the gateway and seal values at once |
| | `max_seconds`, `progress` | none | Time limit, which reaches into each coast, and progress after each |
| `plan_departure` | `orbit` | `"halo_l2_southern"` | The orbit left: a shipped orbit's name |
| | `engines` | instant burns; 2 mm/s^2 | `Engine(name, exhaust_velocity_ms, a_max_ms2, carry_mass)` for each |
| | `keepout_km` | 62,112 | The keepout sphere around the Moon; `None` for none |
| | `seal` | `False` | Also require the Earth-Moon seal on the direct exits |
| | `max_days` | 50 | Longest direct flight; a long limit lets finite-thrust solves wander |
| | `mass_kg` | 1,000 | The vehicle's starting mass |
| | `baseline`, `baseline_burns_ms`, `baseline_points`, `baseline_days` | on; 0.5 to 50 m/s; 16; 150 | The low-energy scan: burn sizes, points around the orbit and longest coast |
| | `judge`, `sun_phases_deg`, `coast_days` | on; every 45 degrees; 3,652.5 | How each ending is judged |
| | `max_seconds`, `progress` | none | Time limit, which reaches into each solve, the scan and each coast |
| `Engine` | `exhaust_velocity_ms` | 3,000 | Gives the propellant |
| | `a_max_ms2` | none | Thrust per unit of initial mass; none for instant burns |
| | `carry_mass` | `True` | Carry the mass in the dynamics |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `sun_earth_jacobi(model, t, x)` | The Sun-Earth Jacobi constant of states in the bicircular model | Instant |
| `sun_earth_gateway(model)` | A `Gateway`: `jacobi_l1`, `jacobi_l2`, `distance_l1`, `distance_l2`, `mu` | Instant |
| `judge_disposal(t, x)` | A `DisposalVerdict`: `checks`, `gateway`, `closed`, `stayed_away`, `sealed`, `passed`, `summary()`, `rows()` | Under a second a year of coast at each angle. Takes `max_seconds` and `progress` |
| `plan_departure()` | A `DepartureTrade`: `options`, `summary()`, `rows()` | Minutes. Takes `max_seconds` and `progress` |
| `least_thrust(problem, guess)` | A `LeastThrust`: `solution`, `level`, `own_level`, `enough`, `capped`, `flyable`, `optimal`, `success`, `as_guess()`, `summary()`, `rows()` | 30 s to 3 minutes from a converged escape. Takes `max_seconds` and `progress` |
| `least_thrust_problem(problem)` | The problem with its thrust level free and minimized, to solve another way | Instant |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `verdict.summary()` | `check` ("pass" or "fail": stayed away in every coast), `stayed_away`, `gateway_closed`, `sun_angles`, `came_back`, `lowest_gateway_margin`, `gateway_jacobi_l1`, `gateway_jacobi_l2`, `earth_moon_jacobi`, `earth_moon_l2`, `earth_moon_sealed`, `complete` |
| `verdict.rows()` | One per Sun angle: `sun_phase_deg`, `sun_earth_jacobi`, `gateway_margin`, `outside_earth_region`, `gateway` ("closed" or "open"), `coast` ("stayed away", "came back", "cut short" or "not flown"), `return_days`, `closest_km` |
| `departure.summary()` | `orbit`, `keepout_km`, `mass_kg`, `cheapest`, `cheapest_delta_v_ms`, `cheapest_propellant_kg`, `low_energy_found`, `complete` |
| `least.summary(mass_kg)` | `converged`, `least_thrust_mms2`, `least_thrust_n`, `own_thrust_n`, `enough` (whether the problem's own engine can fly it), `full_throttle_days`, `flight_days`, `flyable`, `optimal`, `check` ("pass" or "fail") |
| `least.rows()` | One per node of the least-thrust flight, as `solution.rows()`; the control is a throttle between 0 and 1 |
| `departure.rows()` | One per option: `name`, `kind` ("direct" or "low-energy"), `found`, `delta_v_ms`, `propellant_kg`, `flight_days`, `check`, `came_back`, `sun_angles`, `gateway_closed`, `lowest_gateway_margin`, `earth_moon_sealed` |

## Known limits

- The Sun-Earth constant is computed in the bicircular model. In the
  ephemeris model the Sun's orbit is not a circle; there the coasts are the
  test.
- Each direct exit is a local optimum from one seed, the reference escape with
  1 mm/s^2 on each axis.
- The least thrust is a local optimum from one seed too, the one-engine
  escape from a free start, and is found on a constant mass. An electric
  engine at constant power is sized by its power and is not covered.
