# Orbit families and stability

A periodic orbit in the three-body problem is never alone. It belongs to a
family, a continuous curve of orbits, and how it responds to a small push
decides what it is good for: a place to stay cheaply, or a place to leave from
for almost nothing. This page covers the tools for both questions and the theory
behind them. It grows with Phase 4.

## How a small deviation grows

Put a spacecraft a little off a periodic orbit of period $T$. To first order its
deviation $\delta x$ obeys a linear equation whose coefficients repeat every
revolution,

$$
\delta \dot x = A(t)\,\delta x, \qquad A(t + T) = A(t),
$$

where $A$ is the model's Jacobian along the orbit. The state transition matrix
over one period, the monodromy matrix $M = \Phi(T, 0)$, carries a deviation
across one revolution. After $k$ revolutions the deviation is $M^k\,\delta x_0$,
so everything about the orbit's linear stability is in the eigenvalues of $M$.
They are called Floquet multipliers: a deviation along an eigenvector is
multiplied by its multiplier on every revolution.

In the CR3BP the six multipliers are never arbitrary. Three facts fix their
pattern:

- A shift along the orbit stays a shift along the orbit, so one multiplier is 1.
- The orbit has neighbors in its family with a slightly different Jacobi
  constant. That gives a second multiplier of 1.
- The motion is Hamiltonian, so the remaining four come in reciprocal pairs: if
  $\lambda$ is a multiplier, so is $1/\lambda$. What grows going forward shrinks
  going backward.

So the spectrum is $\{1,\ 1,\ \lambda_1,\ 1/\lambda_1,\ \lambda_2,\ 1/\lambda_2\}$,
and each pair is summarized by one number, its stability index

$$
\nu = \tfrac12 \left( \lambda + \frac{1}{\lambda} \right).
$$

| Index | The pair | What a deviation does |
| --- | --- | --- |
| $-1 \le \nu \le 1$ | On the unit circle | Oscillates without growing |
| $\nu > 1$ | Real and positive | Grows, staying on the same side of the orbit |
| $\nu < -1$ | Real and negative | Grows, switching sides on every revolution |
| Two complex indices | Off the axis and the circle | Grows while rotating |

An orbit is linearly stable when both indices lie between -1 and 1.

```python
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.stability import floquet

model = CR3BP(EARTH_MOON.mu)
halo = load_orbit("halo_l2_southern")
stability = floquet(model, halo.x0, halo.period)
print(stability)
```

```text
Period 6.433 days: unstable
  index +0.725291: oscillates without growing
  index -1.1896: grows, switching sides on every revolution
A deviation grows 1.834 times per revolution, tenfold every 24.4 days
```

`stability.modes` holds one entry per pair, with its index, its multiplier, a
plain-language label and, for a growing pair, two unit vectors at the orbit's
starting state: the direction along which a deviation grows and the one along
which it decays. Those two directions are where invariant manifolds start.

### The shipped orbits

| Orbit | Indices | Verdict |
| --- | --- | --- |
| Southern L2 halo | 0.725, -1.190 | Grows 1.83 times a revolution, switching sides |
| 9:2 near-rectilinear halo | 0.706, -1.255 | Grows 2.01 times a revolution, switching sides |
| 4:1 near-rectilinear halo | 0.541, -1.588 | Grows 2.82 times a revolution, switching sides |
| Low prograde | 0.995, 0.077 | Stable |
| Distant retrograde | 0.118, -0.729 | Stable |
| Northern butterfly | 0.887, -0.005 | Stable |
| L1 Lyapunov | 53.67, -2.975 | Grows 107 times a revolution, and 5.8 times in a second direction |
| L4 long period | 0.304, -0.605 | Stable |
| 3:1 resonant | 1.374, 0.949 | Grows 2.32 times a revolution |

### Why the sign matters

JPL's catalog lists one stability index per orbit, built from the size of the
largest multiplier. It says how fast a deviation grows and not which way. The
signed index says both, and the difference is practical.

The southern L2 halo's index is -1.190, so its multiplier is -1.834. A
spacecraft nudged off that orbit is 1.834 times further away one revolution
later and on the opposite side. Flown through the propagator with no linear
theory involved, a step of one part in ten million along the growing direction
comes back multiplied by -1.8339 in every component. Two things follow:

- Its departures alternate. A push made one revolution earlier and scaled down
  by 1.834 arrives as the opposite deviation, so to leave by the same path it
  has to be reversed as well. The orbit's unstable manifold is one twisted
  band, not two separate tubes.
- The index crossing -1 along a family marks a period doubling, where a family
  of twice the period branches off. An unsigned index cannot tell that from a
  crossing of +1, which marks a different kind of branch.

### How the indices are computed

`stability_indices` takes them from the traces of $M$ and $M^2$. With
$s = \lambda + 1/\lambda$ for each pair,

$$
\operatorname{tr} M = 2 + s_1 + s_2, \qquad
\operatorname{tr} M^2 = 2 + (s_1^2 - 2) + (s_2^2 - 2),
$$

which gives $s_1 + s_2$ and $s_1 s_2$, and so both indices as the roots of a
quadratic. The eigenvalues of $M$ would give the same numbers on most orbits.
They fail exactly where it matters: at a branch point two pairs sit at 1
together, the matrix cannot be diagonalized there, and its computed eigenvalues
are good to a few digits only. The traces lose nothing.

The decaying direction has a similar trap. It belongs to the smallest eigenvalue
of $M$, which rounding swamps when the largest is in the hundreds. `floquet`
gets it from a second propagation, backward over one period, where it is the
fastest-growing direction.

### Pitfalls

- **The pair at 1 is not a check.** It does not diagonalize, so it comes out of
  an eigenvalue routine as $1 \pm 10^{-5}$. Use $\det M = 1$ and the reciprocal
  pairing to judge a monodromy matrix.
- **Per revolution is not per day.** A long orbit with a large multiplier can be
  gentler than a short orbit with a small one. Compare `efold_days` or
  `tenfold_days`.
- **Linear only.** The indices describe small deviations. A stable index does
  not promise that a large push stays bounded.
- **Models that depend on time** have no multiplier fixed at 1 and three free
  pairs. Pass `trivial=0`.

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body Problem
and Mission Design*, chapters 4 and 7.

## For the front end

Everything on this page is a plain call that returns plain data.

| Call | Returns | Time |
| --- | --- | --- |
| `floquet(model, x0, period)` | A `Floquet`: `modes`, `stable`, `growth`, `efold_days`, `tenfold_days`, and `summary()`, a dictionary whose keys end in their unit | About 0.2 s an orbit |
| `sample_family(family, ...)` | Shipped members of one of the 42 Earth-Moon families, with no download | Instant |
| `list_families()` | The families that `sample_family` accepts | Instant |

Each mode's `kind` is one of `center`, `saddle`, `flip_saddle` or `spiral`, and
its `label` is the plain-language version. `Floquet.summary()` is ready to send
as JSON.
