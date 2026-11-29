# The viewer

The first visual front end: pick a start orbit and a destination, and watch a
checked trajectory appear in a 3D view of the Earth-Moon system. It runs on your
own machine. A small web server does the solves with the same engine as the rest
of the package, and the page shows the answer.

![The viewer after solving the MOONSET disposal: a spiral out to 1.5 million km, with delta-v, propellant, flight time and a pass badge](images/viewer.png)

## Run it

```sh
pip install "orbitect[web]"
orbitect-web
```

Then open <http://127.0.0.1:8000>. `orbitect-web --port 9000` picks another port.
Nothing is loaded from other sites: three.js is bundled with the package.

## What you choose

- **Start orbit.** One of the nine named orbits shipped with the package. The
  trajectory leaves from the orbit's catalog state, marked Start.
- **Destination.** Two are on offer, both from the [MOONSET benchmark](moonset.md)
  and posed from any start:
  - *Leave the Earth-Moon system:* end at least 1.5 million km away, in orbit
    around the Sun.
  - *Leave and stay out:* the same, with a final burn that seals the way back in.
- **Advanced settings.** Spacecraft mass, thrust, exhaust velocity, the longest
  flight allowed and the radius of the keep-out zone around the Moon. The defaults
  are the MOONSET vehicle: 1 N on 1,000 kg.

## What you get

- **Delta-v** in m/s, **propellant** in kg and **flight time** in days.
- **A pass or fail badge.** The thrust plan is flown through the propagator,
  separately from the optimizer, and the flown path is checked against every
  requirement. The checks behind the badge are one click away.
- **The trajectory**, drawn amber where the engine is on and blue where it coasts,
  with a timeline to scrub or play. The path on screen is the flown one, so what
  you see is what was checked.
- **Two views.** With the Moon held still (the rotating frame, which the solver
  works in) a departure looks like a spiral. With the stars held still (the
  inertial frame) the same flight is a widening arc.

![Close to the Moon on day 2 of the flight: the burn, in amber, carries the spacecraft over the Moon and around the edge of the keep-out zone](images/viewer_departure.png)

The default mission is MOONSET Part 1 and gives the benchmark's answer: 265.2 m/s,
84.6 kg and 42.8 days, with every check passed. Seven of the nine start orbits
solve in 6 to 45 seconds. The low lunar orbit and the butterfly orbit pass inside
the default keep-out zone, and the engine does not yet find a way out for them;
the viewer says so instead of showing a wrong answer.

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

One solve runs at a time. Asking again for a mission that is queued, running or
done returns the same job, so a repeated request costs nothing. Errors come back as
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
    "options": {"keepout_km": 62112.0, "max_days": 120.0}
  },
  "summary": {
    "delta_v_ms": 265.2,
    "propellant_kg": 84.6,
    "duration_days": 42.8,
    "passed": true,
    "verdict": "The trajectory can be flown"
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
  "report": {
    "passed": true,
    "checks": [
      {"name": "Lunar keepout: smallest margin [km]", "desired": ">= -0.39", "value": -0.34, "passed": true}
    ]
  },
  "scene": {
    "frame": "rotating",
    "keepout": {"label": "Keep-out zone", "center_km": [384968.1, 0.0, 0.0], "radius_km": 62112.0},
    "target": {"label": "Disposal distance", "center_km": [0.0, 0.0, 0.0], "radius_km": 1500000.0}
  },
  "solver": {
    "method": "Hermite-Simpson collocation, IPOPT",
    "converged": true,
    "status": "Solve_Succeeded",
    "nodes": 300,
    "cost": 0.3311,
    "cost_type": "l1_control"
  }
}
```

The arrays are shortened here. The trajectory is the flown one from the
feasibility report, with a few points between each pair of mesh nodes. The control
is given at the mesh nodes and is linear in between.

## How it is built

- `orbitect.apps.missions` turns a start, a destination and a vehicle into a
  problem, solves it and checks it. It needs nothing from the web.
- `orbitect.apps.documents` writes the JSON.
- `orbitect.apps.web` is a FastAPI app with a one-at-a-time solve queue, and the
  page itself: plain HTML, CSS and JavaScript modules with no build step.

The Python side is tested with pytest, including one real solve through the API.
The page's logic is tested with `npm test`, and `node tests/web/e2e.mjs` drives the
whole thing in a real browser.

## Limits, for now

- It runs locally. There is no public server.
- Thrust is limited along each axis, as in the MOONSET problem. One steerable
  engine and a free point of departure are in the engine but not yet in the viewer.
- Answers are local optima.
- Orbit-to-orbit transfers are not offered yet.
