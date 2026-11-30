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

## Following a family

### An orbit as the root of equations

Write a periodic orbit as a vector of unknowns $X$ and equations $F(X) = 0$ that
hold exactly when it closes. For an orbit that crosses the x-z plane at a right
angle, as halos, Lyapunov orbits, butterflies and distant retrograde orbits do,
the mirror symmetry of the CR3BP does half the work: if the orbit makes a second
right-angle crossing, its second half mirrors its first and it closes. So

$$
X = (x_0,\ z_0,\ v_{y0},\ T), \qquad
F(X) = \bigl(y,\ v_x,\ v_z\bigr)\ \text{at}\ t = T/2 .
$$

Three equations, four unknowns. The solutions are not a point but a curve, and
that curve is the family. Fixing one unknown picks one member, which is what a
differential corrector does.

`SymmetricShooting` writes these equations, and `PeriodicShooting` writes the
general ones for an orbit with no symmetry: states at several points around the
orbit, each arc required to end where the next begins. Every derivative in
either comes from the propagator's state transition matrix.

### Two ways to take a step

**Natural parameter.** Step one unknown, hold it, solve for the rest. It fails
at a *fold*, where the family turns back in that unknown: past the fold there is
nothing to find.

**Pseudo-arclength.** Step along the curve itself. With the unit tangent $t_k$
at the last member $X_k$ (the direction the Jacobian $DF$ sends to zero),
predict and then correct:

$$
\hat X = X_k + \Delta s\, t_k, \qquad
F(X) = 0, \quad t_k \cdot (X - \hat X) = 0 .
$$

The extra equation keeps the correction at right angles to the step. A fold is
an ordinary point of the curve, so nothing special happens there.

This is not a detail for the halos. Along the southern L2 family the Jacobi
constant falls to a minimum of 3.01518 and rises again, and the starting depth
below the Moon's orbital plane reaches 78,900 km and comes back. Stepping in
either stalls. Stepping in $x_0$ or the period happens to work for this family,
but a general tool cannot count on that.

```python
import numpy as np

from orbitect.orbits.family import continue_family
from orbitect.orbits.shooting import SymmetricShooting

start = [halo.x0[0], 0.0, halo.x0[2], 0.0, halo.x0[4], 0.0]
family = continue_family(
    SymmetricShooting(model),
    start,
    halo.period,
    name="halo",
    toward=("period", 1),  # set off toward longer periods
    max_members=6,
)
for row in family.rows():
    indices = ", ".join(f"{nu:+.3f}" for nu in row["stability_indices"])
    print(f"{row['period_days']:6.3f} days  C = {row['jacobi']:.5f}  indices {indices}")

exact = family.at(period_days=7.0)[0]  # the member with a period of exactly 7 days
print(exact.x0, np.round(family.closest_approach_km(), 0))
```

A `Family` holds its members and gets any orbit in between: `member(s)` by
distance along the family, `at(period_days=...)`, `at(jacobi=...)` or
`at(x=...)` by value. A family can pass through a value twice, so `at` returns a
list. `closest_approach_km()` gives each member's nearest pass of the Moon, to
compare with the surface or a keepout radius.

### The southern L2 halo family, from one orbit

Started from a single orbit near L2 (period 15.14 days) and walked toward the
Moon, the family comes out in 54 members and 16 seconds:

| Along the family | Period | Nearest pass of the Moon's center | What happens |
| --- | --- | --- | --- |
| Start, just off the Lyapunov orbits | 15.14 days | 51,650 km | Violently unstable: the larger index is 606 |
| Jacobi constant at its minimum, 3.015178 | 10.56 days | 17,600 km | The fold. The larger index reaches +1 exactly here |
| A short stable stretch | 10.56 to 9.61 days | | Both indices inside the band |
| First period doubling | 9.61 days | 13,600 km | The smaller index crosses -1 |
| Most unstable member | 8.1 days | | Index -1.69 |
| The Gateway orbit (9:2) | 6.56 days | 2,900 km | Index -1.26 |
| Second period doubling | 6.09 days | 1,858 km | The index returns through -1; stable beyond |
| Perilune at the lunar surface | 6.03 days | 1,737 km | The family goes on, underground |

The near-rectilinear halo orbits are the stretch between the two period
doublings and a little beyond. The stable members past the second doubling are
almost all underground: only 120 km of perilune radius separates that doubling
from the surface.

Every one of the 34 members of JPL's catalog sample that stays above the lunar
surface lies on the continued family: asked for the orbit with the same $x_0$,
the family returns JPL's $z_0$, $v_{y0}$ and period to 7e-12 and its Jacobi
constant to 4e-12.

### Pitfalls

- **Jumping branches.** Too large a step near a branch point can land on the
  other family. The walk halves its step when two consecutive tangents differ
  by more than `max_turn_deg`, or when the corrector ends far from its
  prediction.
- **Equations that repeat each other.** For an orbit with no symmetry, closure
  is six equations per arc, but an arc cannot end with the wrong Jacobi
  constant, so one of them is implied by the rest. A square Newton solve is
  singular at every orbit. `correct` takes least-squares steps instead, which
  do not mind.
- **Where to start counting.** Sliding every point forward along an orbit gives
  the same orbit. The general equations append one row that forbids that slide,
  so a step never contains it.
- **Close passes set a floor.** A half orbit that skims the Moon multiplies a
  rounding error in its start enormously: by ten million for the last catalog
  member, which passes 29 km from the Moon's center. The equations then cannot
  be met to 1e-11, whatever the corrector does, and the walk stops about 80 km
  from the center. With `tol=1e-9` it reaches the catalog's last member.
  Splitting the half orbit into arcs of equal duration does **not** lower this
  floor: all of the sensitivity is in the last arc's dive to perilune. Arcs help
  where errors build up along a whole orbit, not where one pass dominates.
- **Scaling.** Distance along the family mixes positions, velocities and time.
  In the CR3BP's units they are all of order one, so no weights are applied.

Reference: Keller, "Numerical solution of bifurcation and nonlinear eigenvalue
problems", in *Applications of Bifurcation Theory* (1977), for pseudo-arclength
continuation. Doedel and others, "Elemental periodic orbits associated with the
libration points in the circular restricted 3-body problem", International
Journal of Bifurcation and Chaos 17 (2007), applies it to these families.

## Where families branch

### Three ways off the unit circle

Along a family the stability indices change continuously. A pair of multipliers
on the unit circle can only leave it through $+1$, through $-1$, or by colliding
with the other pair. In terms of the index:

| Along the family | Name | What appears |
| --- | --- | --- |
| An index passes $+1$ where the Jacobi constant has an extremum | Fold | Nothing new. The family turns around in energy |
| An index passes $+1$ elsewhere | Branch point | A second family with the same period crosses this one |
| An index passes $-1$ | Period doubling | A family with twice the period branches off |
| The two indices meet and turn complex | Krein collision | No periodic family; motion on tori |

Period doubling is the least obvious and the one that matters most near the
Moon. An index of $-1$ means there is a deviation $v$ that one revolution turns
into its opposite, $M v = -v$. Two revolutions bring it back. So close to the
orbit there are trajectories that close after two turns and not after one: a
new family, born with exactly twice the period.

`find_bifurcations` locates each of these by solving for the family member whose
index equals $\pm 1$, and `branch_family` steps off along the new direction and
continues the family it finds.

```python
from orbitect.orbits.bifurcation import branch_family, find_bifurcations

# From the reference halo toward the Moon, far enough to pass a period doubling.
toward_moon = continue_family(
    SymmetricShooting(model), start, halo.period, name="halo", toward=("x", -1), max_members=10
)
for found in find_bifurcations(toward_moon):
    print(found)

doubling = find_bifurcations(toward_moon)[0]
butterflies = branch_family(toward_moon, doubling, name="butterfly", max_members=4)
print(butterflies.period_days)
```

```text
period doubling at a period of 6.0919 days, Jacobi constant 3.058022: a family with twice the period branches off
[12.18405418 12.18637097 12.19407771 12.21157797]
```

### From L2 to the butterflies

Three families, each found from the one before with nothing but the engine:

| Step | Where | Period | Jacobi constant |
| --- | --- | --- | --- |
| Halos leave the planar Lyapunov family (branch point) | $x_0 = 1.180899$, in the plane | 15.1399 days | 3.152119 |
| Halo family's Jacobi constant turns around (fold) | $x_0 = 1.082868$ | 10.5593 days | 3.015178 |
| First period doubling of the halos | $x_0 = 1.068770$ | 9.6148 days | 3.017144 |
| **Butterflies leave the halos (second period doubling)** | $x_0 = 1.011829$, $z_0 = -0.173914$, $v_{y0} = -0.079931$ | **6.0919 days** | **3.058022** |

The last row is where the butterfly family begins: a near-rectilinear halo orbit
that passes 1,858 km from the Moon's center, 120 km above the surface. JPL's
shortest-period butterfly has a period of 12.183837 days, twice 6.0919185, and a
Jacobi constant of 3.05802218 against 3.05802218 here: they agree to 2.5 parts in
a hundred million and to 6e-9. Continued from that point, the new family passes
through every JPL butterfly in the stretch followed (to 2e-11) and through the
shipped butterfly orbit.

The butterflies are not born stable. At the branch point the halo traversed
twice has an index of exactly $+1$, and the butterflies leave with theirs just
above it. It climbs past 12 before the family reaches a small stable window near
16.5 days, which is where the shipped butterfly sits.

### Pitfalls

- **Resolution.** A bifurcation is found where an index is on opposite sides of
  $\pm 1$ at two neighboring members. Two crossings between the same neighbors
  cancel and are missed, as is an index that touches the line without crossing.
  A smaller `max_step` finds them.
- **Both sides of a period doubling are the same orbits.** A doubled orbit
  crosses the plane at a right angle twice, once on each side of the parent's
  crossing. Stepping off either way gives the same family, seen from its other
  crossing. JPL's butterfly listing itself runs a short way past the branch
  point for this reason.
- **A direction that breaks the mirror.** At the halos' first period doubling
  the new direction has only $y$, $v_x$ and $v_z$: at the halo's starting
  crossing it is antisymmetric. The doubled orbits then make their right-angle
  crossings at the halo's *other* crossing, and `branch_family` starts there. At
  a branch point with such a direction the new family has no mirror symmetry,
  and the general equations take over.
- **The size of the first step.** Too small and the corrector slides back onto
  the parent family, which is also a solution of the doubled equations. Too
  large and it finds nothing. `branch_family` checks that the first member
  really left along the new direction and says so if it did not.

Reference: Zimovan-Spreen, Howell and Davis, "Near rectilinear halo orbits and
nearby higher-period dynamical structures: orbital stability and resonance
properties", Celestial Mechanics and Dynamical Astronomy 132 (2020).

## An atlas from first principles

`compute_family` builds a family for any three-body system from the model alone:
no catalog and no stored orbit. It takes the same arguments as `fetch_family`, so
a computed family and a downloaded one can stand in for each other.

```python
from orbitect.orbits.atlas import compute_family

retrogrades = compute_family("dro", max_members=5)
print(retrogrades.period_days, retrogrades.stable)

around_l1 = compute_family("lyapunov", libration_point=1, max_members=4)
print(around_l1.jacobi)
```

Each family starts from a seed that simple physics supplies, and the corrector
makes it exact:

| Family | Where the seed comes from | Check against JPL |
| --- | --- | --- |
| Lyapunov, at L1, L2 or L3 | The model's Jacobian at the libration point has an in-plane pair of eigenvalues $\pm i\omega$. The eigenvector is a small ellipse of period $2\pi/\omega$ | Catalog members matched to 1.4e-12 at all three points |
| Halo, north or south | The Lyapunov family's first branch point, straight out of the plane | The L2 family is the one continued from JPL's own seed, to 4e-11 |
| Butterfly, north or south | The L2 halo family's period doubling nearest the Moon | Passes through JPL's butterflies and the shipped one |
| Distant retrograde | A circular two-body orbit around the smaller body, flown against the frame's rotation | Passes through the shipped orbit to 2e-13 |
| Resonant, such as 3:1 | A two-body ellipse around the larger body with a period that is a simple fraction of the system's | Passes through the shipped 3:1 orbit to 4e-13 |

The families that grow out of others take `parent=`, so a family already
computed is not computed again:
`compute_family("butterfly", branch="S", parent=halos)`.

Nothing here is specific to the Earth and the Moon. Pass any `System`; for one
without known body radii, the walk does not stop at a surface.

### Which orbits stay clear of a keepout sphere

A keepout sphere around the Moon rules out more than trajectories. It rules out
whole families of starting orbits. `family.outside(radius_km)` says which
members never enter a sphere, and for the 62,112 km sphere of the
[halo escape example](escape.md) the answer is:

| Family | Members that stay outside 62,112 km | Stability of those |
| --- | --- | --- |
| Southern L2 halos, from L2 to the lunar surface | None. The best is the member next to the Lyapunov orbits, which still passes at 51,650 km | |
| Butterflies | None | |
| L1 Lyapunov orbits | None. L1 itself is 58,820 km from the Moon | |
| L2 Lyapunov orbits | Only those reaching less than 3,010 km beyond L2, which is 65,405 km from the Moon | Very unstable: a deviation grows 1,435 times a revolution, tenfold every 4.7 days |
| Distant retrograde orbits | Every member wider than the sphere | Stable |
| 3:1 resonant orbits | All of them; they stay at least 107,900 km away | Unstable |

This is the family-level version of what the escape page found on one orbit.
With the sphere in force, no halo can be left by waiting: the whole family
passes inside it. The orbits that do stay outside are either stable, so nothing
grows there to ride away on, or far from the Moon, or the smallest L2 Lyapunov
orbits. Those last are the interesting ones. They stay clear of the sphere and
are far more unstable than the halo, so in principle a spacecraft there could
leave within days for almost nothing. Whether the path away from one stays
outside the sphere, and what it costs to reach one from a halo, are questions
for the invariant manifolds of the next section.

## For the front end

Everything on this page is a plain call that returns plain data.

| Call | Returns | Time |
| --- | --- | --- |
| `floquet(model, x0, period)` | A `Floquet`: `modes`, `stable`, `growth`, `efold_days`, `tenfold_days`, and `summary()`, a dictionary whose keys end in their unit | About 0.2 s an orbit |
| `continue_family(equations, x0, period, ...)` | A `Family`: `x0`, `period`, `jacobi`, `indices`, `stable`, `arclength`, and `rows()`, one dictionary per member | About 0.3 s a member |
| `family.member(s)`, `family.at(period_days=...)` | A `PeriodicOrbit`, or a list of them | About 0.5 s |
| `family.closest_approach_km()` | Nearest pass of the Moon for each member, in km | About 0.05 s a member |
| `compute_family(family, ...)` | A `Family` computed from the model, with the same arguments as `fetch_family` | 1 to 30 s, by family |
| `family.outside(radius_km)` | Which members never enter a sphere around the Moon | About 0.05 s a member |
| `find_bifurcations(family)` | A list of `Bifurcation`: `kind`, `label`, `orbit`, `arclength`, and `summary()` | About 2 s each |
| `branch_family(family, bifurcation)` | The `Family` that branches off there | As `continue_family` |
| `sample_family(family, ...)` | Shipped members of one of the 42 Earth-Moon families, with no download | Instant |
| `list_families()` | The families that `sample_family` accepts | Instant |

A family is a ribbon of orbits: draw each member from its state and period
(propagate one period), color it by `stable` or by its stability index, and use
`arclength` as the slider that moves along the family. `family.member(s)` gives
the orbit at any slider position.

Each mode's `kind` is one of `center`, `saddle`, `flip_saddle` or `spiral`, and
its `label` is the plain-language version. `Floquet.summary()` is ready to send
as JSON.
