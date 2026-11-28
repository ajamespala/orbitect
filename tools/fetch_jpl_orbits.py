"""Regenerate the shipped orbit data file from JPL's Three-Body Periodic Orbits API.

Run from the repository root:  python tools/fetch_jpl_orbits.py

Each orbit is the catalog member of its family closest to a target period (and
Jacobi constant where given).
"""

from __future__ import annotations

import json
from pathlib import Path

from orbitect.orbits import jpl

OUT = Path(__file__).resolve().parents[1] / "src/orbitect/orbits/data/jpl_orbits.json"

SYNODIC_MONTH_DAYS = 29.530588

# name: (query, target period in days, target Jacobi constant or None, description)
TARGETS: dict[str, tuple[dict[str, str], float, float | None, str]] = {
    "halo_l2_southern": (
        {"family": "halo", "libr": "2", "branch": "S"},
        6.432787,
        3.051240,
        "Near-rectilinear halo orbit around the L2 point beyond the Moon, passing "
        "low over the lunar north pole and lingering over the south; the MOONSET "
        "study's starting orbit.",
    ),
    "nrho_9_2_l2_southern": (
        {"family": "halo", "libr": "2", "branch": "S"},
        SYNODIC_MONTH_DAYS * 2 / 9,
        None,
        "The orbit planned for the lunar Gateway station: a near-rectilinear halo "
        "orbit that goes around nine times for every two lunar months. Closest "
        "catalog member to that period.",
    ),
    "nrho_4_1_l2_southern": (
        {"family": "halo", "libr": "2", "branch": "S"},
        SYNODIC_MONTH_DAYS / 4,
        None,
        "A near-rectilinear halo orbit that goes around four times per lunar "
        "month, a common alternative to the Gateway orbit. Closest catalog member "
        "to that period.",
    ),
    "low_prograde_eastern": (
        {"family": "lpo", "branch": "E"},
        5.958092,
        3.182664,
        "A stable orbit close around the Moon, circling in the same direction the Moon moves.",
    ),
    "distant_retrograde": (
        {"family": "dro"},
        14.51701,
        2.926305,
        "A wide, very stable orbit about 70,000 km from the Moon, circling opposite "
        "to the Moon's motion; similar to the orbit flown by Artemis I.",
    ),
    "butterfly_northern": (
        {"family": "butterfly", "branch": "N"},
        16.51853,
        3.091060,
        "A figure-eight orbit that loops over both sides of the Moon and reaches "
        "high above its north pole.",
    ),
    "lyapunov_l1": (
        {"family": "lyapunov", "libr": "1"},
        28.92525,
        2.911136,
        "A large, strongly unstable flat orbit around the L1 point between the "
        "Earth and the Moon.",
    ),
    "long_period_l4": (
        {"family": "longp", "libr": "4"},
        93.39537,
        2.987998,
        "A slow, stable orbit around the L4 point, 60 degrees ahead of the Moon.",
    ),
    "resonant_3_1": (
        {"family": "resonant", "branch": "31"},
        28.81646,
        3.369612,
        "An Earth orbit in 3:1 resonance with the Moon that sweeps through all of cislunar space.",
    ),
}


def main() -> None:
    orbits = {}
    lagrange = None
    system = None
    for name, (query, period_days, jacobi, description) in TARGETS.items():
        family = jpl.fetch_family(
            query["family"],
            libration_point=int(query["libr"]) if "libr" in query else None,
            branch=query.get("branch"),
            use_cache=False,
        )
        orbit = family.closest(period_days=period_days, jacobi=jacobi)
        system = family.system
        orbits[name] = {
            "description": description,
            "query": query,
            "state": [repr(float(v)) for v in orbit.x0],
            "jacobi": repr(orbit.jacobi),
            "period": repr(orbit.period),
            "stability": repr(orbit.stability),
        }
        print(f"{name}: {orbit.period_days:.6f} d, C {orbit.jacobi}, stability {orbit.stability}")

    # The Lagrange points come with every reply; read them from the last cached one.
    cached = max(jpl.cache_dir().glob("earth-moon_*.json"), key=lambda p: p.stat().st_mtime)
    info = json.loads(cached.read_text())["system"]
    lagrange = {k: info[k] for k in ("L1", "L2", "L3", "L4", "L5")}

    assert system is not None
    document = {
        "source": "NASA/JPL Three-Body Periodic Orbits API, "
        "https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html",
        "units": "nondimensional, barycentric rotating frame",
        "system": {
            "name": system.name,
            "mass_ratio": repr(system.mu),
            "lunit_km": repr(system.LU_km),
            "tunit_s": repr(system.TU_s),
            "lagrange_points": lagrange,
        },
        "orbits": orbits,
    }
    OUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
