# Choosing a starting orbit

## Named orbits

A handful of well-known Earth-Moon orbits ship with the package and work offline.

```python
from orbitect.orbits.catalog import list_orbits, load_orbit

for name, description in list_orbits().items():
    print(f"{name}: {description}")

gateway = load_orbit("nrho_9_2_l2_southern")
gateway.period_days  # about 6.56
gateway.state  # initial state, tagged with its frame
```

Every named orbit is checked in the test suite against JPL's published Jacobi
constant and stability index.

## Any orbit in JPL's catalog

JPL's Three-Body Periodic Orbits catalog holds tens of thousands of orbits.
`fetch_family` downloads one family (once; it is cached on disk afterwards) and
`closest` picks the member nearest to what you ask for. This needs internet access.

```{code-block} python
from orbitect.orbits.jpl import fetch_family

family = fetch_family("halo", libration_point=1, branch="N")
len(family)  # number of orbits in the family
orbit = family.closest(period_days=12.0)
```

Some families pass through the same period twice. Add `jacobi=` or `stability=` to
`closest` to pin one down, or index the family directly with `family[i]`.

Other systems work the same way, for example
`fetch_family("halo", system="sun-earth", libration_point=2, branch="N")`. Each
family carries the constants JPL uses for its system.

## Sharpening or adjusting an orbit

`correct_symmetric` turns an approximate state into a periodic orbit. It can also
move along a family, for example to the member with an exact period:

```python
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.correct import correct_symmetric

gateway = load_orbit("nrho_9_2_l2_southern")
seed = [gateway.x0[0], 0.0, gateway.x0[2], 0.0, gateway.x0[4], 0.0]
exact_period = units.days_to_nd(29.530588 * 2 / 9)  # nine orbits per two lunar months

result = correct_symmetric(CR3BP(EARTH_MOON.mu), seed, exact_period, fix="period")
result.x0  # corrected initial state
```
