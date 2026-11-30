"""Regenerate the shipped family samples from JPL's Three-Body Periodic Orbits API.

Run from the repository root:  python tools/fetch_jpl_families.py

Every Earth-Moon family and branch in the catalog is downloaded and thinned to a
few members spread evenly through it, plus the members with the shortest and the
longest period, so each family can be used and tested without a connection.
Members are stored exactly as JPL publishes them.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import numpy as np

from orbitect.orbits import jpl

OUT = Path(__file__).resolve().parents[1] / "src/orbitect/orbits/data/jpl_families.json"

FIELDS = ("x", "y", "z", "vx", "vy", "vz", "jacobi", "period", "stability")

# Members kept per branch, and the branches that get more because tests follow
# them closely.
DEFAULT_MEMBERS = 8
MEMBERS = {("halo", 2, "S"): 40, ("butterfly", None, "S"): 24}

RESONANCES = ("11", "12", "13", "14", "21", "23", "31", "32", "34", "41", "43")

# (family, libration point, branch) for every Earth-Moon family in the catalog.
REQUESTS: list[tuple[str, int | None, str | None]] = [
    *(("halo", point, branch) for point in (1, 2, 3) for branch in ("N", "S")),
    *(("lyapunov", point, None) for point in (1, 2, 3)),
    *(("vertical", point, None) for point in (1, 2, 3, 4, 5)),
    *(("axial", point, None) for point in (1, 2, 3, 4, 5)),
    *(("longp", point, None) for point in (4, 5)),
    *(("short", point, None) for point in (4, 5)),
    *(("butterfly", None, branch) for branch in ("N", "S")),
    *(("dragonfly", None, branch) for branch in ("N", "S")),
    *(("lpo", None, branch) for branch in ("E", "W")),
    ("dro", None, None),
    ("dpo", None, None),
    *(("resonant", None, branch) for branch in RESONANCES),
]


def download(family: str, point: int | None, branch: str | None) -> dict:
    """Return the catalog's raw reply, so the published digits are kept as text."""
    query = {"sys": "earth-moon", "family": family}
    if point is not None:
        query["libr"] = str(point)
    if branch is not None:
        query["branch"] = branch
    return jpl._download(jpl.API_URL + "?" + urllib.parse.urlencode(query), timeout=300.0)


def main() -> None:
    families = []
    system = None
    for family, point, branch in REQUESTS:
        reply = download(family, point, branch)
        system = reply["system"]
        columns = [reply["fields"].index(name) for name in FIELDS]
        rows = reply["data"]
        count = min(MEMBERS.get((family, point, branch), DEFAULT_MEMBERS), len(rows))
        spread = np.round(np.linspace(0, len(rows) - 1, count)).astype(int)
        # The catalog's order is by Jacobi constant. The shortest and the longest
        # period are often where a family begins or ends, so keep those too.
        periods = [float(row[reply["fields"].index("period")]) for row in rows]
        ends = [int(np.argmin(periods)), int(np.argmax(periods))]
        picks = np.unique(np.concatenate([spread, ends]))
        families.append(
            {
                "family": family,
                "libration_point": point,
                "branch": branch,
                "catalog_size": len(rows),
                "index": [int(i) for i in picks],
                "members": [[str(rows[i][j]).strip() for j in columns] for i in picks],
            }
        )
        print(f"{family} L{point} {branch}: kept {len(picks)} of {len(rows)}")

    assert system is not None
    document = {
        "source": "NASA/JPL Three-Body Periodic Orbits API, "
        "https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html",
        "units": "nondimensional, barycentric rotating frame",
        "system": {
            "name": system["name"],
            "mass_ratio": system["mass_ratio"],
            "lunit_km": system["lunit"],
            "tunit_s": system["tunit"],
        },
        "fields": list(FIELDS),
        "families": families,
    }
    # One family per line keeps the file small and its diffs readable.
    head = json.dumps({k: v for k, v in document.items() if k != "families"}, indent=2)
    body = ",\n    ".join(json.dumps(entry, separators=(",", ":")) for entry in families)
    OUT.write_text(head[:-2] + ',\n  "families": [\n    ' + body + "\n  ]\n}\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
