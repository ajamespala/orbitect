# Station-keeping and mission budgets

Two apps that close a mission's books: what it costs to stay on an unstable
orbit, and every leg of a mission in delta-v and kilograms.

This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/station_keeping.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/station_keeping.ipynb)).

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
keeping station; [with the Sun](#with-the-sun) below carries the orbit into
the model first.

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

## With the Sun

**The idea.** The orbit to keep must be an orbit of the model flown in. With
`model=` the bicircular model, `station_keeping` first carries the shipped
orbit into it with `carry_reference`: the orbit is laid down as a chain of
nodes, three a revolution starting at apolune, and made continuous in the
model as near the original as continuity allows, with the Sun's mass raised
in two steps (the method is on the [fidelity page](fidelity.md)). The carried
orbit is no longer symmetric. It crosses the x-z plane with a $v_x$ of its
own, different at every crossing, so each burn aims at that value and not at
zero:

$$
g(\Delta v) = v_x(t_c) - v_x^{ref}(\text{that crossing}) = 0 ,
$$

with the same gradient as before. The vehicle counts as lost when it is far
from the carried orbit's state at the same crossing.

**Pitfalls.** The carried orbit depends on where the Sun is at the start
(`sun_phase_deg`), so quote more than one. A long chain wanders: 24
revolutions of the 9:2 orbit stay within 3,700 km of the original with at
most 1.2 m/s of $v_x$ at a far crossing, but 56 revolutions move 7,700 km and
reach 16 m/s. The reference is therefore carried only as far as the control
needs, the revolutions asked and the target beyond, and the uncontrolled
baseline is flown only that far too. The bicircular Sun moves on a circle in
the Moon's plane; the real one does not.

Reference: Davis, Bhatt, Howell and others, "Orbit maintenance and navigation
of human spacecraft at cislunar near rectilinear halo orbits", AAS 17-269
(2017), for station-keeping against a reference built in a model with the
Sun.

```{code-block} python
from orbitect.apps.stationkeeping import carry_reference, station_keeping
from orbitect.models.bcr4bp import BCR4BP

sun = BCR4BP.from_system(sun_phase_deg=30.0)
carried = carry_reference("nrho_9_2_l2_southern", sun, revolutions=24)
run = station_keeping("nrho_9_2_l2_southern", model=sun, reference=carried)
print(carried.summary(), run.summary()["mean_per_revolution_ms"])
```

Carrying 24 revolutions takes a minute and a half and the 20 trials a
quarter of an hour, so the page shows this without running it;
`tests/design/test_stationkeeping.py` runs a short version.

**Results.** The 9:2 orbit in the bicircular model, 20 trials of 12
revolutions, default errors:

| Sun's angle at the start | Carried orbit: moved, and $v_x$ at far crossings | Trials held | Per revolution, mean and 95th percentile | Per year, mean and 95th percentile | Propellant a year | Largest burn | Uncontrolled: revolutions until lost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No Sun (the CR3BP, from above) | | 20 of 20 | 17.4 and 24.6 mm/s | 0.97 and 1.37 m/s | 0.32 kg | 65 mm/s | 9 to 14, median 10 |
| 30 degrees | 3,674 km, up to 1.2 m/s | 20 of 20 | 19 and 25 mm/s | 1.05 and 1.38 m/s | 0.35 kg | 68 mm/s | 8 to 16, median 9 |
| 120 degrees | 3,676 km, up to 3.0 m/s | 20 of 20 | 18 and 26 mm/s | 1.00 and 1.42 m/s | 0.33 kg | 73 mm/s | 8 to 14, median 9 |
| 210 degrees | 3,678 km, up to 1.2 m/s | 20 of 20 | 19 and 25 mm/s | 1.05 and 1.38 m/s | 0.35 kg | 68 mm/s | 8 to 16, median 9 |
| 300 degrees | 3,681 km, up to 2.9 m/s | 20 of 20 | 18 and 26 mm/s | 1.00 and 1.42 m/s | 0.33 kg | 73 mm/s | 8 to 14, median 9 |

Kept on an orbit of its own, the vehicle pays about what it pays without the
Sun: a metre per second a year. The Sun moves the orbit by 3,700 km and
changes the budget by a few percent. Angles half a turn apart give the same
numbers, as the Sun's tide repeats every half turn. The cost of the Sun is in
building the reference, not in keeping it.

Why the orbit is carried first: the same control in the same model, aimed at
the CR3BP's orbit instead (six trials of six revolutions, Sun at 30 degrees).

| Reference | Trials held | Per revolution, mean | Largest burn |
| --- | --- | --- | --- |
| The orbit carried into the model | 6 of 6 | 18.9 mm/s | 72 mm/s |
| The CR3BP's orbit, lost at 2,000 km | 0 of 6, all lost in 2 revolutions | 183 mm/s while it lasted | 297 mm/s |
| The CR3BP's orbit, lost only at 50,000 km | 6 of 6 | 124 mm/s | 297 mm/s |

Aimed at an orbit the Sun does not allow, the control spends six and a half
times as much, fighting the Sun every revolution, and does not stay within
2,000 km of where it was told to be.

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

## A mission on the Gateway's orbit

**The idea.** Arrive, stay, leave, each leg from the app that answers it:

- *Arrival.* A trans-lunar trajectory reaches the Moon at a speed
  $v_\infty$ relative to it (about 0.8 to 1.0 km/s for three to five days
  out) and passes the orbit's closest point at
  $\sqrt{v_\infty^2 + 2 GM_{Moon} / r_p}$. One burn there, along the motion,
  slows it to the orbit's own speed $v_p$:
  $\Delta v = \sqrt{v_\infty^2 + 2 GM_{Moon}/r_p} - v_p$. A patched-conic
  estimate of a direct arrival (`perilune_insertion_leg`).
- *Staying.* The station-keeping Monte Carlo above, per year, times the years
  (`station_keeping_leg`).
- *Leaving.* The cheapest burn that takes the vehicle out of the Earth-Moon
  system and keeps it out (`disposal_leg`): a burn scan gives the exits,
  cheapest first, and each is judged as the [disposal planner](disposal.md)
  judges an ending, by coasts with the real Sun at eight angles. The first
  that stays away at every angle is the leg; the row carries the verdict and
  says if a cheaper exit failed.

`nrho_mission` puts the three together. On the 9:2 orbit (it passes 1,193 km
over the Moon at 1.80 km/s), arriving at 0.9 km/s, a year on station at the
95th percentile, for 1,000 kg at 3,000 m/s:

| Leg | Delta-v | Propellant | Where it comes from |
| --- | --- | --- | --- |
| Insertion at perilune | 237.6 m/s | 76.1 kg | patched conic, 0.9 km/s |
| Station-keeping, one year | 1.4 m/s | 0.4 kg | Monte Carlo, 95th percentile |
| Disposal | 0.5 m/s | 0.15 kg | burn scan judged by the disposal planner: out in 115 days, stays away in all 8 ten-year coasts |
| Total | 239.5 m/s | 76.7 kg | |

Arriving at 0.8 or 1.0 km/s the insertion is 195.5 or 283.7 m/s: the arrival
speed is the leg that matters, by two orders of magnitude.

The disposal shows why the planner's check belongs in the trade. The very
cheapest exit, also 0.5 m/s but leaving in 110 days from another place on the
orbit, comes back at two Sun angles in eight. Booked without the check, it
would have looked the same and failed. The coast's length is a named setting
(`coast_days`, ten years by default): how long a disposal must be shown to
stay gone is a project decision still open.

**Pitfalls.** The insertion is a direct estimate with one burn and no
optimization; a low-energy arrival along the orbit's stable manifold costs
far less and takes months, and is not computed here. Ten-year coasts cannot
show a return decades later, and the Sun-Earth gateway is open behind every
coasting exit (see the disposal page). Station-keeping is in the CR3BP.

```python
from orbitect.apps.budget import perilune_insertion_leg

arrive = perilune_insertion_leg("nrho_9_2_l2_southern", v_infinity_kms=0.9)
print(arrive.name, round(arrive.delta_v_ms, 1), "m/s")
```

**Against a published mission.** The roadmap's gate asks for this trade to
reproduce a published NRHO transfer and maintenance cost. The comparison
belongs here, row for row, once the papers can be read:

| Leg | This trade | Published | Source |
| --- | --- | --- | --- |
| Transfer and insertion | 195.5 to 283.7 m/s (0.8 to 1.0 km/s) | pending | pending |
| Maintenance, per revolution | 17.4 mm/s mean, 24.6 at the 95th percentile | pending | pending |
| Maintenance, per year | 0.97 m/s mean, 1.37 at the 95th percentile | pending | pending |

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
| | `model` | the CR3BP | The truth model; with one, the orbit is carried into it first |
| | `reference` | carried on the spot | An orbit already carried into `model` |
| `carry_reference` | `revolutions` | required | Revolutions to carry |
| | `stages` | half the Sun's mass, then all | Models to pass through on the way |
| | `max_seconds`, `progress` | none | Time limit and progress |
| | `mass_kg`, `exhaust_velocity_ms` | 1,000, 3,000 | The vehicle, for propellant; `None` for delta-v alone |
| | `seed` | 0 | Random seed, so a run repeats |
| | `max_seconds`, `progress` | none | Time limit, checked between revolutions, and progress after each trial |
| `Leg` | `delta_v_ms`, `exhaust_velocity_ms`, `margin`, `source` | required, the budget's, 0, "given" | One leg |
| `station_keeping_leg` | `years`, `percentile` | required, `"p95"` | Years on station and which statistic per year |
| `mission_budget` | `mass_kg`, `exhaust_velocity_ms`, `propellant_kg` | 1,000, 3,000, none | The vehicle, the default engine and the tank to check against |
| `perilune_insertion_leg` | `v_infinity_kms` | required | Arrival speed relative to the Moon |
| `disposal_leg` | `burns_ms`, `points`, `days` | 0.5 to 20 m/s, 12, 150 | The scan's burns, places around the orbit and longest coast to leave |
| | `coast_days`, `sun_phases_deg`, `candidates` | 3,652.5, every 45 degrees, 8 | The judging: coast length, Sun angles, and how many exits to judge, cheapest first |
| `nrho_mission` | `orbit`, `v_infinity_kms`, `years`, `percentile`, `coast_days` | the 9:2 orbit, 0.9, 1, `"p95"`, 3,652.5 | The scenario |
| | `station_keeping` | run 20 trials of 12 revolutions | A Monte Carlo already run |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `station_keeping(orbit)` | A `StationKeeping`: `trials`, `uncontrolled_revolutions`, `summary()`, `rows()` | About 2 s a revolution: 20 trials of 12 revolutions take 8 minutes. Takes `max_seconds` and `progress` |
| `crossing_sensitivity(model, t0, x0, count, span)` | `v_x` at a downstream crossing and its gradient | Under a second |
| `target_burn(model, t0, x0, count, span)` | The smallest burn that zeroes it, or brings it to `target` | A few seconds |
| `carry_reference(orbit, model, revolutions)` | A `CarriedReference`: `trajectory`, `times` and `states` of its plane crossings, `converged`, `revolutions`, `summary()` | 4 s a revolution. Takes `max_seconds` and `progress` |
| `mission_budget(legs)` | A `MissionBudget`: `summary()`, `rows()` | Instant |
| `station_keeping_leg(result, years)` | A `Leg` | Instant |
| `Leg(name, delta_v_ms)` | One leg | Instant |
| `perilune_insertion_leg(orbit, v_infinity_kms)` | A `Leg` | Under a second |
| `disposal_leg(orbit)` | A `Leg` with `check` and `note` | About 35 s. Takes `max_seconds` |
| `nrho_mission()` | A `MissionBudget` | About 35 s with a Monte Carlo given; minutes without |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `keeping.summary()` | `trials`, `held`, `revolutions`, `period_days`, `mean_per_revolution_ms`, `p95_per_revolution_ms`, `mean_per_year_ms`, `p95_per_year_ms`, `mean_propellant_per_year_kg`, `uncontrolled_median_revolutions`, `complete`, `check`; with a truth model other than the CR3BP also `reference_converged`, `reference_moved_km`, `reference_largest_vx_ms` |
| `carried.summary()` | `converged`, `revolutions`, `moved_km`, `largest_vx_ms`, `far_crossing_spread_km` |
| `keeping.rows()` | One per trial: `trial`, `held`, `revolutions`, `delta_v_ms`, `delta_v_per_revolution_ms`, `delta_v_per_year_ms`, `largest_burn_ms`, `burns`, `propellant_kg` |
| `budget.summary()` | `legs`, `delta_v_ms`, `propellant_kg`, `final_mass_kg`, `propellant_fraction`, `propellant_on_board_kg`, `propellant_left_kg`, `legs_failing`, `check` |
| `budget.rows()` | One per leg: `name`, `source`, `delta_v_ms`, `margin_fraction`, `exhaust_velocity_ms`, `mass_before_kg`, `propellant_kg`, `mass_after_kg`, `check`, `note` |

## Known limits

- With the Sun the truth is the bicircular model, not the ephemeris, and the
  reference is a chain carried for the revolutions needed, not the orbit's
  periodic counterpart there (the 9:2 orbit repeats with the Sun every nine
  revolutions, and a reference closed on itself over those nine would not
  wander). Station-keeping in the ephemeris needs the dated frame at each
  crossing and is not built.
- The comparison with a published NRHO transfer and maintenance cost (the
  roadmap's gate for these apps) waits on the papers, on a host this build
  could not reach.
- Burns are at apolune only, aimed at one crossing; other targets (a
  perilune burn, two crossings at once) are not offered.
