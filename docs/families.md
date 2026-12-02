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

## Leaving an orbit: invariant manifolds

### Tubes of free trajectories

An unstable periodic orbit has trajectories that leave it and trajectories that
arrive at it, each without thrust. Those that leave form its *unstable
manifold*: followed backward in time they approach the orbit. Those that arrive
form its *stable manifold*. For an orbit with one growing mode each is a
two-dimensional surface, a tube or band of trajectories, and each is a road that
costs nothing to travel.

To compute one, carry the growing direction $v_u$ around the orbit with the
state transition matrix and take the growth out,

$$
e(t) = \frac{\Phi(t, 0)\, v_u}{|\lambda|^{t/T}},
$$

then step a small distance off the orbit along $e$ at points around it and fly
each start forward. For the stable manifold, use the decaying direction and fly
backward. `manifold` does this, and ends each flight when it reaches a region
you name or leaves one it must stay in.

### What a deviation's size means

A deviation $\delta x = a\, e(t)$ along that direction has an *amplitude* $a$,
and the amplitude does one thing: it grows by $|\lambda|$ per revolution,
$a(t) = a_0\, |\lambda|^{(t - t_0)/T}$.

A real deviation is never purely along $e$. The amplitude is read off by the
*adjoint* direction $w(t)$, the left eigenvector of the monodromy matrix carried
round the orbit and scaled so that $w \cdot e = 1$:

$$
a = w(t) \cdot \delta x .
$$

It is blind to everything that does not grow. That matters more than it sounds.
A kicked spacecraft runs slightly ahead of or behind the orbit, and near a close
pass of the Moon that harmless timing shift is thousands of times larger than
the deviation that counts. Measured as a plain distance between two states, a
1 mm/s kick at perilune appears to grow 38,000 times in four revolutions.
Measured through the adjoint it grows 11.3 times, which is $1.834^4$.

### The best push

A burn changes velocity, so a small burn $\Delta v$ at phase $t$ starts an
amplitude

$$
a_0 = w_v(t) \cdot \Delta v ,
$$

with $w_v$ the velocity half of $w$. So the best direction to burn is along
$w_v(t)$, the amplitude gained per unit of delta-v is $|w_v(t)|$, and the best
place to burn is where that is largest. `floquet_frame` computes all three
round the orbit.

```python
from orbitect.orbits.manifolds import floquet_frame

frame = floquet_frame(model, halo.x0, halo.period)
best = int(np.argmax(frame.gain))
print(frame.rows()[best]["phase_days"], frame.best_push[best])
print(frame.gain[best] / frame.gain[0])
```

On the reference halo, flown and confirmed at every phase to better than a part
in a thousand:

| Where on the orbit | Best direction to burn | Amplitude started per unit of delta-v |
| --- | --- | --- |
| Perilune, day 3.22 | Along or against the velocity | 2.86 times apolune's best |
| Apolune, day 0 | Mostly along $x$: (0.94, 0.33, -0.06) | A burn along the velocity gets a third of it |

The peak at perilune is sharp. Six hours either side, the gain is back near its
apolune value.

### From a burn to an arrival

Once a deviation is large enough to matter, the spacecraft is on the unstable
manifold, and its future depends on one number: the amplitude $A$ when it next
passes the orbit's starting point. Amplitudes that differ by a factor of the
multiplier are the same trajectory a revolution apart. So one sweep of
amplitudes across a single factor of $|\lambda|$, on each side of the orbit,
covers every trajectory that leaves. `map_departures` flies each once, without
thrust, against the problem's own constraints and goal. That is the departure
map.

A burn starts amplitude $a_0$, which reaches the map after $n$ passes as
$A = a_0\, |\lambda|^{(nT - t)/T}\, \mathrm{sign}(\lambda)^n$. Turned round, the
smallest burn that arrives within a flight time $t_{\max}$, for a mapped
amplitude that arrives a time $\tau$ after its pass, is

$$
\Delta v = \frac{|A|}{|w_v(t)|\; |\lambda|^{(nT - t)/T}},
\qquad n = \left\lfloor \frac{t_{\max} - \tau}{T} \right\rfloor .
$$

Every revolution of patience divides the burn by $|\lambda|$. The cost of
leaving is a straight line on a logarithmic scale: the multiplier sets its
slope, and the map and the best push set its height.

```python
from orbitect.optimize.departure import map_departures
from orbitect.verify.benchmarks import escape_problem

day = 86400.0 / EARTH_MOON.TU_s
free = escape_problem(keepout_km=None, max_days=150)  # the halo, with no keepout sphere
departures = map_departures(free, halo.period)
print(departures)

aimed = departures.trade([120 * day, 150 * day])  # each aim is flown before it is kept
for row in aimed.rows(aimed.candidates):
    print(f"{row['delta_v_ms']:.4f} m/s, arriving on day {row['flight_days']:.0f}")
```

Every aim is flown through the propagator with the problem's own vehicle, mass
included, and returned as an ordinary burn scan. For the halo with no keepout
sphere, leaving the Earth-Moon system:

| Flight allowed | One burn found by scanning and shrinking | Aimed by the manifold | Propellant, 1,000 kg at 3,000 m/s | Arrival: predicted, flown |
| --- | --- | --- | --- | --- |
| 100 days | 0.39 m/s | 0.095 m/s | 32 g | day 98.2, day 99.5 |
| 120 days | 0.10 m/s | 0.014 m/s | 4.5 g | day 118.2, day 117.7 |
| 150 days | 0.003 m/s | 0.0007 m/s | 0.2 g | day 149.8, day 149.8 |

The aimed burns are four to seven times smaller, each made at perilune along or
against the velocity. A quarter of the manifold escapes outward, 15 of the 60
mapped trajectories, which is why about a quarter of a scan's burns do.

### With a keepout sphere

With the 62,112 km sphere the map of the halo is empty in a particular way:
every trajectory that leaves ends inside the sphere within a day and a half,
because the halo itself goes there. No burn of this kind can work, and `trade`
says so.

The [atlas](#which-orbits-stay-clear-of-a-keepout-sphere) pointed at the
smallest L2 Lyapunov orbits as the ones that stay outside the sphere and are
unstable enough to leave. Their map settles it. For the orbit reaching 2,773 km
beyond L2:

| | With the sphere | Without it |
| --- | --- | --- |
| Trajectories leaving on the far side from the Moon | All 12 escape, never entering the sphere | All 12 escape, by the same paths |
| Trajectories leaving on the Moon's side | All 12 enter the sphere | None arrives within 120 days |
| Burn to be away within 56 days | 4.6 mm/s | 4.6 mm/s |
| Within 60 days | 1.4 mm/s | 1.4 mm/s |
| Within 70 days | 0.003 mm/s | 0.003 mm/s |

Predicted and flown arrivals agree to a tenth of a day. On this orbit the
sphere costs nothing: the road out lies on the side away from the Moon. The
orbit grows a deviation tenfold every 4.7 days, so the burn stops mattering
almost at once, and what sets the 55 days is the coast out to 1.5 million km.

So a low-energy way out exists with the keepout sphere in force. It starts from
a small L2 Lyapunov orbit, not from the halo. What it costs to move from the
halo to that orbit is a transfer problem for the sections and phases ahead, and
it is the number that decides whether the route is worth taking.

### Where the theory stops

- **A burn also moves the spacecraft beside a neighboring orbit.** It changes
  the Jacobi constant by $\delta C = -2\, v \cdot \Delta v$, and the neighbor in
  the family with that Jacobi constant has a slightly different growth and
  period. The effect is of second order but compounds every revolution: for a
  14 mm/s burn at perilune the amplitude is 0.7 percent below the plain law
  after five passes. `map_departures` takes the family's slopes
  $d\ln|\lambda|/dC$ and $dT/dC$ from two neighbors found by continuation and
  uses them; that removes about half of the mismatch.
- **What a burn starts besides the growing mode.** A burn also excites motion
  that does not grow. The trajectory is the mapped one only once the growing
  part has outgrown the rest, so a burn is aimed only if its deviation grows by
  `settle` (10 by default) before the map takes over. On the halo that puts the
  limit near 0.4 m/s and 100 days. Larger burns and shorter flights belong to
  the burn scan and the optimizer; a direct exit is hundreds of m/s and has
  nothing to do with the manifold.
- **Timing near the edges.** Theory and flight agree on the arrival to within
  about a day on the halo, so the very smallest aim for a limit sometimes
  arrives just late. `trade` flies aims from the smallest up and keeps the first
  that arrives in time.
- **A floor.** A stored orbit does not close exactly, and its own miss grows
  like any other deviation. Burns below a hundred times that miss are not aimed.
  On a real spacecraft the floor is navigation: these burns are smaller than
  most thrusters can deliver or orbit determination can see.
- **Offsets.** A manifold start is good to the square of its step. `offset` is
  the largest amplitude of the map, and 0.01 (about 3,900 km and 10 m/s for the
  Earth and Moon) has given the same answers as 0.001 here.
- **A negative multiplier.** The two sides of the halo's manifold are one band,
  a revolution apart. The map flies both sides to cover it.

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body Problem
and Mission Design*, chapter 4. Gómez, Koon, Lo, Marsden, Masdemont and Ross,
"Connecting orbits and invariant manifolds in the spatial restricted three-body
problem", Nonlinearity 17 (2004), for the spatial case.

## Sections and free transfers

### Turning a flow into points

Comparing whole trajectories is the hard way to find where two families of them
meet. A *Poincaré section* is a surface the flow crosses, and the idea is to
record only the crossings. A trajectory becomes a sequence of points, and a tube
of trajectories becomes a curve.

Take the plane through the Moon at right angles to the Earth-Moon line,
$x = 1 - \mu$. In the planar problem at a fixed Jacobi constant $C$, a crossing
of it is described completely by two numbers, $(y, v_y)$: the plane fixes $x$,
and the Jacobi constant gives the last component,

$$
v_x = \pm\sqrt{2\,\Omega(x, y) - C - v_y^2},
$$

with the sign set by the direction of the crossing. So two trajectories at the
same Jacobi constant that cross at the same $(y, v_y)$ are the same trajectory.

### Where two manifolds meet

A trajectory on the unstable manifold of one orbit came from that orbit. A
trajectory on the stable manifold of another will arrive at that one. A
trajectory on both does both, without thrust: a *heteroclinic connection*, a
transfer that costs nothing.

On the section each manifold is a curve, labeled by the phase of its orbit that
each trajectory left from or arrives at: $P_u(\tau_1)$ and $P_s(\tau_2)$. A
connection is a pair of phases at which the curves meet,

$$
P_s(\tau_2) - P_u(\tau_1) = 0 ,
$$

two equations in two unknowns. `find_connections` flies both manifolds to the
section, finds where the two curves come closest, and refines each place with
Gauss-Newton steps. The derivative of a crossing with respect to its start is
the state transition matrix with the crossing's own timing taken out, so that
the result stays on the plane:

$$
\frac{\partial P}{\partial x_0}
= \left( I - \frac{f\, n^{\mathsf T}}{n \cdot f} \right) \Phi(t_c, 0),
$$

with $f$ the rate of change of the state at the crossing and $n$ the plane's
normal.

```python
from orbitect.orbits.connections import find_connections
from orbitect.orbits.manifolds import SphereRegion
from orbitect.orbits.poincare import Section


def lyapunov_orbit(point, jacobi):
    family = compute_family(
        "lyapunov",
        libration_point=point,
        stability=False,
        stop=lambda x0, period: bool(model.jacobi_constant(x0) < jacobi - 0.01),
    )
    return family.at(jacobi=jacobi)[0]


moon = [EARTH_MOON.x_secondary, 0.0, 0.0]
through_moon = Section(
    "x", EARTH_MOON.x_secondary, direction=1, keep=lambda state: bool(state[1] < 0.0)
)
surface = SphereRegion("Moon surface", moon, 1737.4 / EARTH_MOON.LU_km)
found = find_connections(
    model,
    lyapunov_orbit(1, 3.15),
    lyapunov_orbit(2, 3.15),
    through_moon,
    duration=30 * day,
    samples=60,
    candidates=2,
    stay_in=[surface],
)
for transfer in found:
    print(transfer, f"with {transfer.delta_v_ms:.1e} m/s at the section")
```

### An L1 Lyapunov orbit to an L2 Lyapunov orbit, for nothing

At a Jacobi constant of 3.15, below L2's 3.1722 so that the way past both points
is open, the L1 orbit has a period of 12.61 days and the L2 orbit 15.16. Their
manifolds cross the plane through the Moon, below it, in two curves that
intersect:

| | First transfer | Second transfer |
| --- | --- | --- |
| Crossing of the plane, from the Moon's center | 30,644 km | 19,170 km |
| Flight time, 20 km off one orbit to 20 km off the other | 28.22 days | 28.28 days |
| To the section, then from it | 12.3 + 15.9 days | 12.3 + 16.0 days |
| Gap between the two legs at the section | 0.08 mm | 0.11 mm |
| Burn that would close it | 4 nm/s | 8 nm/s |
| Flown in one piece from its start: miss at the end | 16 m | 70 m |

The last row is the check that matters. Only the starting state is kept, 20 km
from the L1 orbit; it is flown for 28 days with no burn and no knowledge of the
arrival leg, and it ends beside the L2 orbit where the arrival leg said it
would. A third crossing of the curves exists too, on a trajectory that passes
124 km from the Moon's center; the lunar surface rules it out.

An exact connection takes forever, since it leaves its first orbit and reaches
its second only in the limit. The 28 days is the time between a step of 20 km
off each orbit. Start and end four times closer and the same transfers take 5.3
days longer, which is exactly the time the two orbits need to grow a deviation
fourfold.

With the 62,112 km keepout sphere there is no such transfer. Both pass 19,000 to
31,000 km from the Moon, and the L1 orbit itself lies inside the sphere.

### Pitfalls

- **One Jacobi constant.** The two orbits must share it, or no point of the
  section belongs to both manifolds. Arriving at the L2 orbit with 3.16 instead
  of 3.15 costs at least 11 m/s, the price of that change in energy at the
  crossing's speed. `find_connections` then returns the closest approach of the
  two manifolds, with its gap and its burn stated: a place to start an
  optimizer from, not a transfer.
- **A step off the orbit changes the Jacobi constant.** By the square of the
  step, which is small but enough to keep two legs from meeting to better than
  a metre. Each start has its speed trimmed to put it back on its orbit's
  value, a change of the same order as the step's own error.
- **The plane passes through the Moon.** Trajectories that cross it close to the
  Moon's center are collisions, with enormous speeds. Name the surface as a
  region to stay out of.
- **Three dimensions.** For halos the section has four free coordinates, and two
  curves in four dimensions generally miss. A free transfer between two halos
  is the exception; expect a small burn.
- **Which crossing.** A manifold crosses a plane many times. The first crossing
  gives the shortest transfers; later ones give others, and the cut grows
  ragged quickly.

Reference: Koon, Lo, Marsden and Ross, "Heteroclinic connections between
periodic orbits and resonance transitions in celestial mechanics", Chaos 10
(2000).

## Where a coasting spacecraft cannot go

### The Jacobi constant as a wall

Every section above used the Jacobi constant as a label. It is also a fence.
With $v$ the speed in the rotating frame,

$$
C = 2\,\Omega(x, y, z) - v^2, \qquad
2\,\Omega = x^2 + y^2 + \frac{2(1-\mu)}{r_1} + \frac{2\mu}{r_2},
$$

and a speed squared cannot be negative. A spacecraft that coasts with Jacobi
constant $C$ can only be where

$$
2\,\Omega(x, y, z) \ge C .
$$

That set is its *Hill region*. Its boundary, where the speed would be zero, is
the *zero-velocity surface*. Nothing about the trajectory is needed to draw it:
the surface depends on the position and one number.

$\Omega$ is large in three places: close to the Earth, close to the Moon, and
far from the axis the system turns about, where the $x^2 + y^2$ term wins. So at
a high Jacobi constant the Hill region is three separate rooms: one around each
body and one outside. A spacecraft in one room stays there, however chaotic its
path.

### Five gateways

The rooms join where $\Omega$ has a saddle, and its saddles are the libration
points. Each point's Jacobi constant, taken at rest there, is the value below
which that way opens:

| Opens | Jacobi constant | What changes |
| --- | --- | --- |
| L1 | 3.188341 | The rooms around the Earth and the Moon join |
| L2 | 3.172160 | The way out past the Moon opens |
| L3 | 3.012147 | The way out on the far side of the Earth opens |
| L4, L5 | 2.987997 | Nothing in the orbital plane is forbidden |

The last value is exactly $3 - \mu(1 - \mu)$. `gateways` computes all five for
any mass ratio, and `open_gateways` says which are open at a given constant.

```python
from orbitect.orbits.hill import gateways, open_gateways, speed

print(gateways(model))
print(open_gateways(model, halo.jacobi))
```

An open gateway allows a passage and does not promise one. With the Jacobi
constant 0.002 below L2's, a spacecraft 100,000 km beyond the Moon and aimed
straight at it is still turned aside: the neck there is 12,000 km to each side
and the turning frame bends the path away from it. The trajectories that
do go through are the ones inside the manifold tubes of the Lyapunov orbit in
the neck, which is why the sections above matter.

A closed gateway is a promise. That same spacecraft with the constant 0.001
above L2's never comes closer to the barycenter than L2 in 200 days of flight.
This is what the reference escape's final condition buys: it ends with the
Jacobi constant 0.001 above L2's, outside, and the way back is shut for good.

The shipped orbits sort themselves by which ways are open:

| Orbit | Jacobi constant | Open |
| --- | --- | --- |
| 3:1 resonant | 3.3696 | None: it is in the Earth's room |
| Low prograde | 3.1827 | L1 |
| Butterfly | 3.0911 | L1, L2 |
| Southern L2 halo | 3.0512 | L1, L2 |
| Gateway's orbit | 3.0489 | L1, L2 |
| Distant retrograde | 2.9263 | All |
| L1 Lyapunov | 2.9111 | All |

Every halo in the family can leave past L2 with no change of energy at all,
which is the physical reason its cheapest departures cost millimetres per
second. The low prograde orbit cannot: at its Jacobi constant L2 is shut, and
no small push changes that. It first has to lower its constant by 0.0105.

### What a burn does to the wall

A burn changes the speed at a fixed position, so along the velocity it changes
the Jacobi constant by

$$
\Delta C = -2\,v\,\Delta v .
$$

The same burn moves the wall most where the spacecraft is fastest. On the
reference halo, 1 m/s changes $C$ by 0.0037 at perilune, where the speed is
1,908 m/s, and by 0.00018 at apolune, where it is 95 m/s. This is the Oberth
effect in the rotating frame, and it is a second reason, beside the gain of the
previous section, that perilune is where a burn is worth most.

`speed(model, positions, jacobi)` gives the speed the constant implies at any
position, and not-a-number where the spacecraft cannot be, which makes it the
coloring of a map.

### In three dimensions

The table's last row is true only in the plane. Away from it there is no
$x^2 + y^2$ term to help: on the axis the system turns about, $2\,\Omega$ falls
off as $2/|z|$, so the spacecraft can never be higher than about $2/C$ above the
plane. For the reference halo that ceiling is 254,000 km up. Below L4's value
the forbidden region leaves the orbital plane and stays as two bowls above and
below it, around that axis. It never disappears.

```python
from orbitect.orbits.hill import zero_velocity_curve, zero_velocity_surface

curves = zero_velocity_curve(model, 3.1)  # in the orbital plane
upright = zero_velocity_curve(model, 2.9, plane="xz", bounds=(-1.5, 1.5, -1.2, 1.2))
surface = zero_velocity_surface(model, halo.jacobi)  # a mesh of triangles
print(len(curves), len(upright), surface.vertices.shape, surface.open)
```

`zero_velocity_curve` cuts the surface with a plane and returns closed lines.
In the orbital plane their number tells the story of the first table: three
curves above L1's value, two between L1 and L2, one horseshoe between L2 and
L3, two lobes around L4 and L5 below L3, and none below L4.
`zero_velocity_surface` returns the surface itself as vertices and triangles.
Both find the surface on a grid and then move every point onto it with Newton's
method along the gradient the dynamics model already supplies, so each returned
point satisfies $2\,\Omega = C$ to rounding (measured $10^{-15}$) whatever the
grid.

### Pitfalls

- **It bounds a coast, not a burn.** Thrust changes $C$, so a powered arc walks
  through the wall. Draw the surface for the Jacobi constant of each coast.
- **Only in the three-body model.** With the Sun, or the Moon's eccentricity,
  $C$ drifts and the wall leaks slowly. A sealed escape is sealed in this model;
  the higher-fidelity models of Phase 5 measure how well that holds.
- **Rotating frame.** The surface is fixed in the frame that turns with the
  Moon. In an inertial picture it turns once a month.
- **Allowed is not reachable.** The region says where a trajectory may be, not
  where it goes. Reaching a room through a neck is the manifolds' business.
- **Grid resolution.** A neck narrower than a grid cell can be drawn closed when
  it is open, or the reverse. `open_gateways` is exact; trust it over the
  picture, and raise `samples` near a gateway's value.

Reference: Szebehely, *Theory of Orbits* (1967), chapter 4; Koon, Lo, Marsden
and Ross, *Dynamical Systems, the Three-Body Problem and Mission Design*,
chapter 2.

## For the front end

Everything on this page is a plain call that returns plain data.

| Call | Returns | Time |
| --- | --- | --- |
| `floquet(model, x0, period)` | A `Floquet`: `modes`, `stable`, `growth`, `efold_days`, `tenfold_days`, and `summary()`, a dictionary whose keys end in their unit | About 0.2 s an orbit |
| `continue_family(equations, x0, period, ...)` | A `Family`: `x0`, `period`, `jacobi`, `indices`, `stable`, `arclength`, and `rows()`, one dictionary per member | About 0.3 s a member |
| `family.member(s)`, `family.at(period_days=...)` | A `PeriodicOrbit`, or a list of them | About 0.5 s |
| `family.closest_approach_km()` | Nearest pass of the Moon for each member, in km | About 0.05 s a member |
| `compute_family(family, ...)` | A `Family` computed from the model, with the same arguments as `fetch_family`. By default it keeps the first member that passes below a body's surface, to mark where the family meets the body; `keep_below_surface=False` ends it one member sooner, so that every member can be flown | 1 to 30 s, by family |
| `family.outside(radius_km)` | Which members never enter a sphere around the Moon | About 0.05 s a member |
| `find_bifurcations(family)` | A list of `Bifurcation`: `kind`, `label`, `orbit`, `arclength`, and `summary()`. The list has `complete`, False if `max_seconds` cut the search short | About 2 s each |
| `branch_family(family, bifurcation)` | The `Family` that branches off there | As `continue_family` |
| `floquet_frame(model, x0, period)` | A `FloquetFrame`: growing and decaying directions, `gain` and `best_push` at each phase, and `rows()` | About 1 s |
| `manifold(model, x0, period, kind=..., duration=...)` | A `Manifold`: one `Trajectory` per start, `outcomes`, `closest_approach_km()` and `rows()` | About 0.1 s a trajectory |
| `map_departures(problem, period)` | A `DepartureMap`: `rows()`, `aims(max_flight_time)`, `predict(...)`, and `trade(flight_times)`, which returns a `BurnScan` | About 10 s, then 1 s an aim |
| `crossings(model, start, section, duration)` | Every crossing of a plane along a flight: `time` and `state` | Under 0.1 s |
| `cut_manifold(model, tube, section, duration)` | A `Cut`: where each trajectory of a manifold crosses the plane, and `rows()` | About 0.1 s a trajectory |
| `find_connections(model, orbit_a, orbit_b, section, duration=...)` | A list of `Connection`: `summary()`, `is_free()`, `delta_v_ms`, `flight_days`, and `fly(model)` for the path | 10 to 30 s |
| `gateways(model)`, `open_gateways(model, jacobi)` | The Jacobi constant at which each libration point opens, and which are open: dictionaries keyed `L1` to `L5` | Instant |
| `speed(model, positions, jacobi)` | The speed at each position, nondimensional, and not-a-number where a coast cannot be | Instant |
| `zero_velocity_curve(model, jacobi, plane=..., offset=...)` | A list of closed lines, each an array of points (n, 3), nondimensional, rotating frame | About 0.02 s |
| `zero_velocity_surface(model, jacobi, samples=49)` | A `ZeroVelocitySurface`: `vertices`, `triangles`, `open`, and `summary()` with `vertices_km` and `triangles` as lists | 0.04 s at 25 samples, 0.2 s at 49, 1.2 s at 97 |
| `sample_family(family, ...)` | Shipped members of one of the 42 Earth-Moon families, with no download. `order="along"` puts them in order along the family, and `arclength` is then the slider position; the default is the catalog's order, by Jacobi constant, which jumps back and forth where that constant turns around | Instant |
| `list_families()` | The families that `sample_family` accepts | Instant |

`continue_family`, `compute_family`, `find_bifurcations` and `manifold` take
`max_seconds` and `progress`, as described in the [guide](guide.md). A family or a tube cut short
by its limit has `complete` False and holds what was reached.

A walk also gives up on any single trial orbit that takes more than `patience`
(default 25) times the slowest member accepted so far, and never less than one
second, and shortens its step instead. This is what lets a family that grows
toward a body end on its own: the L3 Lyapunov family, whose large members graze
the Earth, takes about half a minute where it took several. `progress` is told
each time the step is shortened.

A family is a ribbon of orbits: draw each member from its state and period
(propagate one period), color it by `stable` or by its stability index, and use
`arclength` as the slider that moves along the family. `family.member(s)` gives
the orbit at any slider position.

A manifold is a set of trajectories to draw as a tube; color each by its
`outcome`. Pass `max_step` (0.02 is two hours) to `manifold` or
`fly_to_regions` for paths dense enough to draw: without it the stored states
are the integrator's own steps, hours apart on a quiet coast. `FloquetFrame.rows()` gives, at each point of the orbit, how
effective a burn is there and which way to point it, which is an arrow and a
color along the orbit. A departure map's `trade` returns the same `BurnScan`
the viewer already knows how to show.

A section is a plot of its own: each cut is a curve in the plane of two
coordinates, and a connection is a point where two curves cross. `Cut.rows()`
gives the points, and `Connection.fly(model)` gives the path to draw in the 3D
view.

A Hill region is a translucent surface in the 3D view and a shaded area in a
plan view: send `ZeroVelocitySurface.summary()` straight to a mesh, or shade the
plane by `speed` and outline it with `zero_velocity_curve`. Tie the Jacobi
constant to a slider and the gateways open and close as it moves;
`open_gateways` gives the plain labels ("the way out past the Moon is open").
The surface has 38,000 vertices at the default 49 samples and four times that
at 97, so use 25 while a slider is being dragged.

Each mode's `kind` is one of `center`, `saddle`, `flip_saddle` or `spiral`, and
its `label` is the plain-language version. `Floquet.summary()` is ready to send
as JSON.
