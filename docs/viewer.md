# The viewer

The visual front end, in a 3D view of the Earth-Moon system. It does two things.
*Plan a flight*: pick a start orbit and a destination, and watch a checked
trajectory appear. *Browse orbits*: pick a family of periodic orbits and slide
along it, with each orbit's stability and its distance from the Moon in plain
words. It comes in two forms. The [demo](https://ajamespala.github.io/orbitect/app/) runs in a browser
with nothing to install and shows answers computed ahead of time. The full viewer
runs on your own machine, where a small web server does live solves with the same
engine as the rest of the package.

![The viewer after solving the reference escape: a spiral out to 1.5 million km, with delta-v, propellant, flight time and a pass badge](images/viewer.png)

## Run it

```sh
pip install "orbitect[web]"
orbitect-web
```

Then open <http://127.0.0.1:8000>. `orbitect-web --port 9000` picks another port,
and `--time-limit 600` gives hard missions ten minutes instead of the default three.
Nothing is loaded from other sites: three.js is bundled with the package.

## Plan a flight

### What you choose

- **Start orbit.** One of the nine named orbits shipped with the package. The
  trajectory leaves from the orbit's catalog state, marked Start.
- **Destination.** Two are on offer, both from the [halo escape example](escape.md)
  and posed from any start:
  - *Leave the Earth-Moon system:* end at least 1.5 million km away, in orbit
    around the Sun.
  - *Leave and stay out:* the same, with a final burn that seals the way back in.
- **Advanced settings.** Each is a named setting of the engine with a default;
  the [guide](guide.md) lists them all.

  | Setting | Default | Meaning |
  | --- | --- | --- |
  | Spacecraft mass | 1,000 kg | With the thrust, sets the thrust acceleration |
  | Thrust | 1 N | Available along each axis |
  | Exhaust velocity | 3,000 m/s | Converts delta-v to propellant; does not change the trajectory |
  | Longest flight | 120 days | Upper limit on the flight time |
  | Keep-out zone around the Moon | 62,112 km | The trajectory stays outside this sphere; at least the Moon's radius |
  | Leave the orbit | at the marked start | Or at the best point on the orbit, found by a second solve |

### What you get

- **Delta-v** in m/s, **propellant** in kg and **flight time** in days.
- **A pass or fail badge**, backed by two reports that each answer one question,
  with the checks behind them one click away:
  - *Can it be flown?* The thrust plan is flown through the propagator,
    separately from the optimizer, and the flown path is checked against every
    requirement.
  - *Is it a local optimum?* The solver's multipliers are turned into costates
    and tested against Pontryagin's conditions. Passing means small changes
    cannot improve the answer; a different, better trajectory may still exist.
- **What each limit costs.** For every limit in the problem, how much the flight
  would save for each unit it were loosened. In the default mission the keep-out zone costs
  0.7 m/s per 100 km of radius; a limit the flight never reaches costs nothing.
- **Every measure of the flight**: delta-v, per-axis thrust effort, thrust energy
  and flight time, whichever one was minimized.
- **The trajectory**, drawn amber where the engine is on and blue where it coasts,
  with a timeline to scrub or play. The path on screen is the flown one, so what
  you see is what was checked.
- **Two views.** With the Moon held still (the rotating frame, which the solver
  works in) a departure looks like a spiral. With the stars held still (the
  inertial frame) the same flight is a widening arc.

![Close to the Moon on day 2 of the flight: the burn, in amber, carries the spacecraft over the Moon and around the edge of the keep-out zone](images/viewer_departure.png)

The default mission is the reference escape and gives its reference answer: 264.6 m/s,
84.4 kg and 42.5 days, with every check in both reports passed. Letting the solver choose where to
leave the orbit brings it down to 156.9 m/s. Seven of the nine start orbits solve,
in 10 seconds to 2 minutes. The low lunar orbit and the butterfly orbit pass inside the
default keep-out zone, and the engine does not yet find a way out for them; the
viewer says so instead of showing a wrong answer.

## Browse orbits

![The southern L2 halo family as a ribbon of 41 orbits, colored by stability, with a near-rectilinear halo orbit chosen: 6.47 days a lap, 2,709 km from the Moon's center, unstable, inside the keep-out zone](images/viewer_family.png)

The second tab shows a whole family of periodic orbits at once, as a ribbon: one
thin line per orbit, with the chosen one drawn bold.

- **Family of orbits.** All 42 Earth-Moon families of
  [JPL's catalog](orbits.md), under plain headings: around L1, L2, L3, L4 and L5,
  around the Moon, and in step with the Moon (the resonant orbits). The viewer
  opens on the southern L2 halos, which run from beside L2 into the
  near-rectilinear halo orbits over the Moon's pole.
- **Along the family.** The bar at the bottom slides from one end of the family
  to the other, by [distance along the family](families.md), and the view follows
  the orbit nearest the handle. The arrow keys step one orbit at a time.
- **Color is stability.** Green orbits are stable: a small error in position or
  speed stays small. The rest run from yellow to magenta by how fast an error
  grows, and the panel says it in days: "a small error grows tenfold every
  4.9 days". An orbit that is unstable only over years is called nearly stable.
- **Two checks on every orbit**, each a plain pass or fail:
  - *Stays outside the keep-out zone.* The orbit's closest pass of the Moon's
    center against the zone's radius. Orbits that enter the zone are drawn faded,
    in the view and on the bar, and the panel counts how many of the family stay
    outside.
  - *Clears the Moon's surface.* Some catalog orbits pass below it; the viewer
    says so instead of drawing them as if they could be flown.
- **Advanced.** The keep-out radius (62,112 km by default; moving it recounts at
  once, with nothing recomputed), the Jacobi constant, the stability index and
  the growth of an error per lap.
- **Two views.** With the Moon held still each orbit is a closed loop. With the
  stars held still the chosen orbit is drawn for one month: it no longer closes,
  and follows the Moon around the Earth.

A link can point at a family: `#orbits/dro` opens the browser on the distant
retrograde orbits.

On the southern L2 halos this shows the family-level result of the
[families page](families.md) at a glance: all 41 orbits are faded, because every
one of them enters the 62,112 km zone.

## From Python

The viewer is a thin layer over `orbitect.apps.missions`, which works on its own:

```python
from orbitect.apps.missions import Mission, Vehicle, fly

mission = Mission(
    start="halo_l2_southern",
    destination="leave_earth_moon",
    vehicle=Vehicle(mass_kg=1000.0, thrust_n=1.0, exhaust_velocity_ms=3000.0),
)
result = fly(mission)

print(
    f"{result.delta_v_ms:.1f} m/s, {result.propellant_kg:.1f} kg, "
    f"{result.duration_days:.1f} days: {result.verdict}"
)
print(result.report)
```

A family for the browser comes from the same module:

```python
from orbitect.apps.missions import browse_family

halos = browse_family("halo-l2-s")
for member, outside in zip(halos.members, halos.outside(62112.0)):
    print(
        f"{member.orbit.period_days:5.2f} days, {member.moon_closest_km:7.0f} km from the Moon, "
        f"{'stable' if member.stability.stable else 'unstable'}, "
        f"{'outside' if outside else 'inside'} the zone"
    )
```

`browse_family` puts the catalog's members in order along the family. The catalog
lists them by Jacobi constant, which turns around partway along many families, so
its order hops from one side of the turn to the other. Each member is then
measured with the engine: one period of its path, its stability from
`floquet`, and its closest pass of the Moon.

## The API

A solve takes from seconds to a minute and measuring a family a few seconds, so
each is a job: post it, then poll.

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | status and version |
| `GET /api/options` | start orbits, destinations, defaults, limits and the system's geometry |
| `GET /api/orbits/{name}` | one period of a start orbit, for drawing |
| `GET /api/families` | the families that can be browsed, with plain names |
| `POST /api/jobs` | 202 and a job; the body gives a `kind` (`solve` or `family`) and a `request`, and anything left out takes its default |
| `GET /api/jobs/{id}` | the job: `queued`, `running` with progress, `done` with a result, or `failed` with a reason |
| `POST /api/solves`, `GET /api/solves/{id}` | the same for a solve alone: the body is the mission itself |

Interactive documentation is at `/docs` while the server runs. That one page
loads its scripts from a public CDN, so it needs a connection; the viewer does not.

```sh
curl -X POST http://127.0.0.1:8000/api/solves \
  -H "Content-Type: application/json" \
  -d '{"start": "distant_retrograde", "destination": "leave_earth_moon"}'
```

```sh
curl -X POST http://127.0.0.1:8000/api/jobs \
  -H "Content-Type: application/json" \
  -d '{"kind": "family", "request": {"id": "halo-l2-s"}}'
```

Every kind of job shares one queue. One job runs at a time, for at most three
minutes, and reports progress as it goes: a message, and for a family the share
of its orbits measured so far. Asking again for work that is queued, running or
done returns the same job, so a repeated request costs nothing. Errors come back as
`{"error": {"code": "...", "message": "..."}}` with a message fit to show a person.

### A solve

A finished solve carries an `orbitect.solve/1` document. Every key that holds a
physical quantity ends in its unit, and every block of states names its frame.
Positions are measured from the Earth-Moon barycenter.

```json
{
  "schema": "orbitect.solve/1",
  "request": {
    "start": "halo_l2_southern",
    "destination": "leave_earth_moon",
    "vehicle": {"mass_kg": 1000.0, "thrust_n": 1.0, "exhaust_velocity_ms": 3000.0},
    "options": {"keepout_km": 62112.0, "max_days": 120.0, "free_departure": false}
  },
  "summary": {
    "delta_v_ms": 264.6,
    "propellant_kg": 84.4,
    "duration_days": 42.5,
    "departure_days": 0.0,
    "passed": true,
    "verdict": "The trajectory can be flown and is a local optimum"
  },
  "measures": {
    "minimized": "Per-axis thrust effort",
    "delta_v_ms": 264.6,
    "per_axis_effort_ms": 337.0,
    "thrust_energy_m2s3": 0.132,
    "flight_days": 42.5
  },
  "trajectory": {
    "frame": "rotating",
    "source": "propagated",
    "t_days": [0.0, 0.012],
    "position_km": [[396521.2, 0.0, -69670.2], [396520.9, -98.3, -69671.0]],
    "velocity_kms": [[0.0, -0.0948, 0.0], [0.0006, -0.0948, -0.0015]]
  },
  "control": {
    "frame": "rotating",
    "interpolation": "linear",
    "t_days": [0.0, 0.048],
    "acceleration_ms2": [[0.001, 0.0, -0.001], [0.001, 0.0, -0.001]],
    "limit_ms2": 0.001,
    "limit_type": "per_axis"
  },
  "reports": [
    {
      "id": "feasibility",
      "title": "Can it be flown?",
      "method": "The thrust plan was flown through the propagator, ...",
      "passed": true,
      "checks": [
        {"name": "Lunar keepout: smallest margin [km]", "desired": ">= -0.39", "value": -0.34, "passed": true}
      ]
    },
    {
      "id": "optimality",
      "title": "Is it a local optimum?",
      "method": "The solver's multipliers were turned into costates ...",
      "passed": true,
      "checks": [
        {"name": "Thrust law: largest gap to the best allowed control", "desired": "<= 1e-02", "value": 4.0e-07, "passed": true}
      ]
    }
  ],
  "prices": [
    {"name": "Lunar keepout", "active": "day 4.30", "value": 0.006986, "unit": "m/s per km"},
    {"name": "Earth surface", "active": "no", "value": 0.0, "unit": "m/s per km"}
  ],
  "scene": {
    "frame": "rotating",
    "keepout": {"label": "Keep-out zone", "center_km": [384968.1, 0.0, 0.0], "radius_km": 62112.0},
    "target": {"label": "Disposal distance", "center_km": [0.0, 0.0, 0.0], "radius_km": 1500000.0}
  },
  "solver": {
    "method": "Hermite-Simpson collocation, IPOPT",
    "converged": true,
    "status": "Solve_Succeeded",
    "nodes": 295,
    "cost": 0.3311,
    "cost_type": "l1_control"
  }
}
```

The arrays are shortened here. The trajectory is the flown one from the
feasibility report, with a few points between each pair of mesh nodes. The control
is given at the mesh nodes and is linear in between. `reports` is a list, so a
further check can be added without changing the format, and `summary.passed` is
true only if every report passes. `prices` come from the Pontryagin report; a
price's `active` says in words when the flight is on that limit.

### A family

A finished family job carries an `orbitect.family/1` document, with the same
rules. Keys ending in `_nd` are in the engine's nondimensional units.

```json
{
  "schema": "orbitect.family/1",
  "id": "halo-l2-s",
  "label": "L2 halo orbits, southern",
  "description": "Three-dimensional loops around L2, ...",
  "group": "Around L2",
  "source": "catalog",
  "request": {"id": "halo-l2-s", "source": "catalog"},
  "summary": {
    "members": 41,
    "stable_members": 9,
    "period_days": {"min": 3.19, "max": 15.14},
    "arclength_nd": 2.791
  },
  "frame": "rotating",
  "members": [
    {
      "index": 0,
      "arclength_nd": 0.0,
      "period_days": 15.14,
      "jacobi_nd": 3.1521,
      "moon_closest_km": 51650.0,
      "stability": {
        "stable": false,
        "stability_index": 606.1,
        "growth_per_revolution": 1212.2,
        "tenfold_days": 4.91,
        "modes": [
          {"kind": "saddle", "label": "grows, staying on the same side of the orbit"},
          {"kind": "center", "label": "oscillates without growing"}
        ]
      },
      "state_nd": [1.1809, 0.0, -0.0001, 0.0, -0.1559, 0.0],
      "t_days": [0.0, 0.06275],
      "position_km": [[460200, 0, -40], [460194, -860, -40]]
    }
  ],
  "bifurcations": [],
  "scene": {
    "frame": "rotating",
    "moon": {"center_km": [384968.1, 0.0, 0.0], "radius_km": 1737.4}
  }
}
```

The members are in order along the family, and `arclength_nd` is what the slider
runs on. Each path covers one period, with points spaced evenly in distance, so a
fast pass of the Moon is as smooth as the slow far side; `t_days` gives the time
of each point. Positions are rounded to the km. A member stays outside a sphere
around the Moon exactly when its `moon_closest_km` is larger than the sphere's
radius, so a page can move a keep-out zone without asking again. A stable orbit's
`tenfold_days` is `null`. `bifurcations` is empty for a catalog family; it is
there for families computed from the model, which come next.

`GET /api/families` returns the menu as an `orbitect.families/1` document: each
family's `id`, `label`, `description`, `group`, number of `members` and range of
`period_days`, and the `default` family to open on.

## The demo

```sh
python -m orbitect.apps.web.demo site
```

writes the viewer into `site` as plain files, with every start orbit and
destination solved once by the real engine using the default spacecraft, and
every family of orbits measured once. Any file
server can host the folder. The documentation build does this on every change to
the main branch and publishes the result beside these pages, so the demo always
shows what the current engine computes.

In the demo the flight's advanced settings are shown but locked, because answers
exist only for the defaults. A mission the engine cannot solve keeps its
plain-language reason. The orbit browser works in full, keep-out radius included,
because that check is made in the page. `--start NAME` limits the export to chosen
start orbits and `--family ID` to chosen families, `--time-limit` sets how long
one solve or one family may take (300 seconds by default) and `--jobs N` runs N
at once.

The 42 families add 2.4 MB of files to the site, 0.9 MB as a web server sends
them compressed, and about half a minute to the export. The page fetches a family
only when it is chosen: 50 kB for a typical one, 244 kB for the largest.

## How it is built

- `orbitect.apps.missions` is the adapter between a person's choices and the
  engine. It turns a start, a destination and a vehicle into a problem, solves it
  and checks it, and it orders and measures a family of orbits. It needs nothing
  from the web.
- `orbitect.apps.documents` writes the JSON.
- `orbitect.apps.web` is a FastAPI app with a one-at-a-time job queue for every
  kind of long computation, and the page itself: plain HTML, CSS and JavaScript
  modules with no build step.
- `orbitect.apps.web.demo` exports the page with precomputed answers.

The Python side is tested with pytest, including one real solve through the API.
The page's logic is tested with `npm test`. `node tests/web/e2e.mjs` drives the
live viewer in a real browser, and `node tests/web/e2e_demo.mjs` does the same for
an exported demo.

## Limits, for now

- Live solves run locally. The public demo shows precomputed answers for the
  default spacecraft; a hosted solver is planned for a later phase.
- Thrust is limited along each axis and the per-axis effort is minimized, as in
  the escape reference problem. One steerable engine and the choice of cost are in the
  engine but not yet in the viewer: those solves take minutes and fail more often.
- Answers are local optima, and the second report says so honestly: it cannot
  rule out a better trajectory elsewhere. The [guide](guide.md) explains how far
  to trust an answer.
- Orbit-to-orbit transfers are not offered yet.
- The orbit browser shows the catalog's shipped members, 8 to 41 a family, so the
  slider moves in steps. Their order along the family is worked out from the
  members themselves, which is reliable where they are close together and less so
  across a wide gap. Families computed from the model, with as many members as
  wanted, their branch points and the families that branch off them, come next.
