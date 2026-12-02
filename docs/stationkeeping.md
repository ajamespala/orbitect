# Station-keeping and mission budgets

Two apps that close a mission's books: what it costs to stay on an unstable
orbit, and every leg of a mission in delta-v and kilograms.

## Station-keeping: x-axis crossing control

**The idea.** A halo or near-rectilinear halo orbit is symmetric about the
x-z plane of the rotating frame and crosses it at right angles, with no
velocity along x, at apolune and at perilune. An orbit drifting off its
reference shows it first as a growing $v_x$ at those crossings. So at each
apolune a burn is chosen to make $v_x = 0$ at a crossing several revolutions
downstream, and nothing else: it keeps the orbit's shape rather than chasing
the reference's position, and lets the dynamics do the rest.

One condition, three unknowns: the smallest burn that meets it comes from
Newton's method on the minimum-norm step,

$$
g(\Delta v) = v_x(t_c) = 0, \qquad
\Delta v_{k+1} = \Delta v_k - \frac{g}{|\nabla g|^2}\, \nabla g .
$$

The crossing time $t_c$ moves with the burn. With $\Phi$ the state
transition matrix to the crossing and $f$ the dynamics there, the gradient
at the moving crossing, where $y = 0$, is

$$
\nabla g = \Phi_{v_x, v} - \frac{\dot v_x}{\dot y}\, \Phi_{y, v} .
$$

The state transition matrix comes from the propagator, and the tests check
the gradient against finite differences (to $10^{-7}$).

**The Monte Carlo.** The state is never known exactly. Each burn is computed
from the true state plus a navigation error (1 km and 1 cm/s on each axis,
one sigma, by default) and carried out with an execution error of 1.5% on
each axis. Each trial flies a number of revolutions; many trials give the
budget as statistics. Beside them, the same first navigation error is flown
with no burns at all, to show what control buys.

**Pitfalls.** The target must be far enough downstream for the instability
to show, and not so far that the linear step stops converging; six and a
half revolutions (the 13th crossing) suits the 9:2 orbit. The navigation
error sets a floor under every burn: most of the budget is the cost of not
knowing where the vehicle is. Results scatter, so quote percentiles. The
reference must be an orbit of the truth model: with the Sun, the CR3BP's 9:2
orbit drifts 1,930 km and gains about 10 m/s of $v_x$ in one revolution, so
station-keeping on it in the bicircular model would be fighting the Sun, not
keeping station (see Known limits).

Reference: Guzzetti, Zimovan, Howell and Davis, "Stationkeeping analysis for
spacecraft in lunar near rectilinear halo orbits", AAS 17-395 (2017).

```python
from orbitect.apps.stationkeeping import station_keeping

monte_carlo = station_keeping("nrho_9_2_l2_southern", trials=2, revolutions=2)
print(monte_carlo.summary()["mean_per_revolution_ms"], monte_carlo.summary()["check"])
```

**Results.** Twelve revolutions each, in the CR3BP, with the default errors
and a 1,000 kg vehicle at 3,000 m/s:

| Orbit | Trials held | Per revolution, mean and 95th percentile | Per year, mean and 95th percentile | Propellant a year | Largest burn | Uncontrolled: revolutions until lost |
| --- | --- | --- | --- | --- | --- | --- |
| 9:2 near-rectilinear halo (6.56 days) | 20 of 20 | 17.4 and 24.6 mm/s | 0.97 and 1.37 m/s | 0.32 kg | 65 mm/s | 9 to 14, median 10 |
| The reference L2 halo (6.43 days) | 10 of 10 | 15.2 and 20.9 mm/s | 0.86 and 1.19 m/s | 0.29 kg | 60 mm/s | 10 to 21, median 11 |

The 20 trials of the first row take about eight and a half minutes. Control
holds the orbit for as long as it is flown; without it the same first
navigation error loses the orbit within about two months. Ten times better
navigation costs less (tested), as the floor argument says it should.

## The trade calculator

**The idea.** A mission is a sequence of legs, each with a delta-v and an
engine. Each leg's propellant follows from the mass it starts with:

$$
m_{k+1} = m_k\, e^{-\Delta v_k / v_{e,k}}, \qquad m_{p,k} = m_k - m_{k+1} .
$$

The mass ratios multiply, so the total propellant does not depend on the
order of the legs, though each leg's share does. With one engine the total is
the rocket equation of the summed delta-v; with several it is not. A margin
multiplies a leg's delta-v and is always shown.

**Pitfalls.** A delta-v from a low-thrust solve that carried the vehicle's
mass gives the same propellant through the rocket equation at the same
exhaust velocity: a check, not a double count. Station-keeping scales with
time on station, so say how many years.

Reference: Wertz, Everett and Puschell (eds.), *Space Mission Engineering:
The New SMAD* (2011), chapter 19.

```python
from orbitect.apps.budget import Leg, mission_budget, station_keeping_leg

legs = [
    Leg("Transfer and insertion", 400.0, source="transfer designer"),
    station_keeping_leg(monte_carlo, years=5.0),
    Leg("Disposal", 163.6, margin=0.1, source="disposal planner"),
]
budget = mission_budget(legs, mass_kg=1000.0, exhaust_velocity_ms=3000.0, propellant_kg=250.0)
for row in budget.rows():
    print(row["name"], round(row["delta_v_ms"], 1), "m/s", round(row["propellant_kg"], 1), "kg")
print(budget.summary()["check"])
```

The transfer leg here is a placeholder number; from the transfer designer or
the disposal planner it is read off their results, with `source` naming
them. Comparing with a published NRHO transfer and maintenance cost is the
roadmap's gate for this app and waits on the papers (see Known limits).

## Settings

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `station_keeping` | `orbit` | `"nrho_9_2_l2_southern"` | A shipped orbit symmetric about the x-z plane, starting on it |
| | `trials`, `revolutions` | 20, 12 | Monte Carlo trials, and revolutions in each |
| | `target_half_revolutions` | 13 | Which crossing downstream each burn aims at, in half turns |
| | `nav_position_km`, `nav_velocity_ms` | 1, 0.01 | One-sigma navigation error on each axis |
| | `execution_fraction` | 0.015 | One-sigma burn error on each axis, as a fraction of the burn |
| | `min_burn_ms` | 0 | Burns smaller than this are skipped |
| | `drift_limit_km` | 2,000 | Farther than this from the reference at apolune counts as lost |
| | `model` | the CR3BP | The truth model |
| | `mass_kg`, `exhaust_velocity_ms` | 1,000, 3,000 | The vehicle, for propellant; `None` for delta-v alone |
| | `seed` | 0 | Random seed, so a run repeats |
| | `max_seconds`, `progress` | none | Time limit, checked between revolutions, and progress after each trial |
| `Leg` | `delta_v_ms`, `exhaust_velocity_ms`, `margin`, `source` | required, the budget's, 0, "given" | One leg |
| `station_keeping_leg` | `years`, `percentile` | required, `"p95"` | Years on station and which statistic per year |
| `mission_budget` | `mass_kg`, `exhaust_velocity_ms`, `propellant_kg` | 1,000, 3,000, none | The vehicle, the default engine and the tank to check against |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `station_keeping(orbit)` | A `StationKeeping`: `trials`, `uncontrolled_revolutions`, `summary()`, `rows()` | About 2 s a revolution: 20 trials of 12 revolutions take 8 minutes. Takes `max_seconds` and `progress` |
| `crossing_sensitivity(model, t0, x0, count, span)` | `v_x` at a downstream crossing and its gradient | Under a second |
| `target_burn(model, t0, x0, count, span)` | The smallest burn that zeroes it | A few seconds |
| `mission_budget(legs)` | A `MissionBudget`: `summary()`, `rows()` | Instant |
| `station_keeping_leg(result, years)` | A `Leg` | Instant |
| `Leg(name, delta_v_ms)` | One leg | Instant |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `keeping.summary()` | `trials`, `held`, `revolutions`, `period_days`, `mean_per_revolution_ms`, `p95_per_revolution_ms`, `mean_per_year_ms`, `p95_per_year_ms`, `mean_propellant_per_year_kg`, `uncontrolled_median_revolutions`, `complete`, `check` |
| `keeping.rows()` | One per trial: `trial`, `held`, `revolutions`, `delta_v_ms`, `delta_v_per_revolution_ms`, `delta_v_per_year_ms`, `largest_burn_ms`, `burns`, `propellant_kg` |
| `budget.summary()` | `legs`, `delta_v_ms`, `propellant_kg`, `final_mass_kg`, `propellant_fraction`, `propellant_on_board_kg`, `propellant_left_kg`, `check` |
| `budget.rows()` | One per leg: `name`, `source`, `delta_v_ms`, `margin_fraction`, `exhaust_velocity_ms`, `mass_before_kg`, `propellant_kg`, `mass_after_kg` |

## Known limits

- Station-keeping runs with the CR3BP as truth. With the Sun the reference
  must be the orbit's counterpart in that model, from the model continuation
  on the [fidelity page](fidelity.md); that pairing is not built yet.
- The comparison with a published NRHO transfer and maintenance cost (the
  roadmap's gate for these apps) waits on the papers, on a host this build
  could not reach.
- Burns are at apolune only, aimed at one crossing; other targets (a
  perilune burn, two crossings at once) are not offered.
