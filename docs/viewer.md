# The viewer

The first visual front end: pick a start orbit and a destination, and watch a
checked trajectory appear in a 3D view of the Earth-Moon system. It comes in two
forms. The [demo](https://ajamespala.github.io/orbitect/app/) runs in a browser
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

## What you choose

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

## What you get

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

## The API

A solve takes from seconds to a minute, so it is a job: post it, then poll.

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | status and version |
| `GET /api/options` | start orbits, destinations, defaults, limits and the system's geometry |
| `GET /api/orbits/{name}` | one period of a start orbit, for drawing |
| `POST /api/solves` | 202 and a job; the body names the mission, and anything left out takes its default |
| `GET /api/solves/{id}` | the job: `queued`, `running` with progress, `done` with a result, or `failed` with a reason |

Interactive documentation is at `/docs` while the server runs. That one page
loads its scripts from a public CDN, so it needs a connection; the viewer does not.

```sh
curl -X POST http://127.0.0.1:8000/api/solves \
  -H "Content-Type: application/json" \
  -d '{"start": "distant_retrograde", "destination": "leave_earth_moon"}'
```

One solve runs at a time, for at most three minutes. Asking again for a mission
that is queued, running or done returns the same job, so a repeated request costs
nothing. Errors come back as
`{"error": {"code": "...", "message": "..."}}` with a message fit to show a person.

### The result

A finished job carries an `orbitect.solve/1` document. Every key that holds a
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

## The demo

```sh
python -m orbitect.apps.web.demo site
```

writes the viewer into `site` as plain files, with every start orbit and
destination solved once by the real engine using the default spacecraft. Any file
server can host the folder. The documentation build does this on every change to
the main branch and publishes the result beside these pages, so the demo always
shows what the current engine computes.

In the demo the advanced settings are shown but locked, because answers exist only
for the defaults. A mission the engine cannot solve keeps its plain-language
reason. `--start NAME` limits the export to chosen start orbits, `--time-limit`
sets how long one solve may run (300 seconds by default) and `--jobs N` runs N
solves at once.

## How it is built

- `orbitect.apps.missions` turns a start, a destination and a vehicle into a
  problem, solves it and checks it. It needs nothing from the web.
- `orbitect.apps.documents` writes the JSON.
- `orbitect.apps.web` is a FastAPI app with a one-at-a-time solve queue, and the
  page itself: plain HTML, CSS and JavaScript modules with no build step.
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
