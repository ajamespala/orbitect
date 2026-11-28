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
