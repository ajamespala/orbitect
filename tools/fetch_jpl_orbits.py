"""Regenerate the validation orbit data file from JPL's Three-Body Periodic Orbits API.

Run from the repository root:  python tools/fetch_jpl_orbits.py

Each validation orbit is the catalog member of its family closest to a target period
and Jacobi constant. Values are stored exactly as the API returns them.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"
OUT = Path(__file__).resolve().parents[1] / "src/orbitect/orbits/data/jpl_validation_orbits.json"

# name: (API query, target period in days, target Jacobi constant)
TARGETS: dict[str, tuple[dict[str, str], float, float]] = {
    "halo_l2_southern": ({"family": "halo", "libr": "2", "branch": "S"}, 6.432787, 3.051240),
    "low_prograde_eastern": ({"family": "lpo", "branch": "E"}, 5.958092, 3.182664),
    "distant_retrograde": ({"family": "dro"}, 14.51701, 2.926305),
    "butterfly_northern": ({"family": "butterfly", "branch": "N"}, 16.51853, 3.091060),
    "lyapunov_l1": ({"family": "lyapunov", "libr": "1"}, 28.92525, 2.911136),
    "long_period_l4": ({"family": "longp", "libr": "4"}, 93.39537, 2.987998),
    "resonant_3_1": ({"family": "resonant", "branch": "31"}, 28.81646, 3.369612),
}


def main() -> None:
    orbits = {}
    system = None
    for name, (query, period_days, jacobi) in TARGETS.items():
        url = API + "?" + urllib.parse.urlencode({"sys": "earth-moon", **query})
        with urllib.request.urlopen(url, timeout=120) as response:
            reply = json.load(response)
        system = reply["system"]
        days = float(system["tunit"]) / 86400.0

        def distance(
            row: list, days: float = days, p: float = period_days, c: float = jacobi
        ) -> float:
            return abs(float(row[7]) * days - p) / p + abs(float(row[6]) - c)

        row = min(reply["data"], key=distance)
        orbits[name] = {
            "query": query,
            "state": [s.strip() for s in row[:6]],
            "jacobi": repr(row[6]),
            "period": str(row[7]).strip(),
            "stability": repr(row[8]),
        }
        print(f"{name}: period {float(row[7]) * days:.6f} d, C {row[6]}, stability {row[8]}")

    assert system is not None
    document = {
        "source": "NASA/JPL Three-Body Periodic Orbits API, https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html",
        "units": "nondimensional, barycentric rotating frame",
        "system": {
            "name": system["name"],
            "mass_ratio": system["mass_ratio"],
            "lunit_km": repr(system["lunit"]),
            "tunit_s": repr(system["tunit"]),
            "lagrange_points": {k: system[k] for k in ("L1", "L2", "L3", "L4", "L5")},
        },
        "orbits": orbits,
    }
    OUT.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
