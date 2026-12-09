# The viewer

The visual front end, in a 3D view of the Earth-Moon system. It does three
things. *Plan a flight*: pick a start orbit and a destination, and watch a
checked trajectory appear. *Browse orbits*: pick a family of periodic orbits and
slide along it, with each orbit's stability and its distance from the Moon in
plain words. *Compare routes*: every kind of answer for one trip on one chart of
delta-v and propellant against flight time, with a keep-out zone and without. It
comes in two forms. The [demo](https://ajamespala.github.io/orbitect/app/) runs in a browser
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

## Plan a flight

### What you choose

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
  | Spacecraft mass | 1,000 kg | At the start, propellant included; with the thrust, sets the thrust acceleration |
  | Thrust | 1 N | Available along each axis |
  | Propellant on board | 200 kg | What the tanks hold. With the mass carried, a limit the solver keeps to; otherwise checked after the solve. The page says how much is left |
  | Exhaust velocity | 3,000 m/s | Converts what the engine spends (thruster effort, or delta-v for one engine) to propellant; changes the trajectory only when the spacecraft gets lighter as it burns. Not for the electric engine, which picks its own |
  | Electrical power | 3,000 W | Electric engine only: the power it runs at |
  | Power that reaches the jet | 60 % | Electric engine only: the rest is lost as heat |
  | Lowest and highest specific impulse | 1,500 s and 3,000 s | Electric engine only: the band a typical Hall thruster fires at. With the power it sets the thrust |
  | Longest flight | 120 days | Upper limit on the flight time |
  | Keep-out zone around the Moon | 62,112 km | The trajectory stays outside this sphere; at least the Moon's radius |
  | Leave the orbit | at the marked start | Or at the best point on the orbit, found by a second solve |
  | Model | the Earth and the Moon | Or with the Sun, placed by the date; one more solve |
  | Date at the marked start | 1 Jan 2027 | Places the Sun, and labels the timeline with dates |
  | Engine | thrusters on each axis | Or one engine that points anywhere, an electric engine at constant power, or instant burns |
  | Make as small as possible | propellant | Or thrust energy, or flight time; thrusters only |
  | Check the answer again by the indirect method | off | Solve it again from its costates and say whether the two agree, or why the method does not apply |
  | The spacecraft gets lighter as it burns | off | Carry the mass in the dynamics, which makes the tanks a limit; not with instant burns or thrust energy, always on for the electric engine |

The exhaust velocity is shown as a specific impulse too, $I_{sp} = v_e / g_0$ with
$g_0 = 9.80665$ m/s², since engines are often sold by it: 3,000 m/s is 306 s.
After a flight the page says how much propellant is left of what is on board.
Every vehicle number is the user's: mass, thrust, exhaust velocity or power, and
the propellant on board.

#### The tanks as a limit

When the spacecraft gets lighter as it burns, the final mass is part of the
answer, and the tanks become one more limit on it:
$m(t_f) \ge m_0 - m_{\text{tank}}$. The solver keeps to it like the keep-out
zone, so it never returns a flight that needs more than is on board; if none
fits, the page says so and suggests more propellant, a longer flight or the best
point to leave from. Like every limit it has a price, shown with the others: what
one more kg in the tanks would buy. Minimizing propellant, the tanks either have
room (price zero) or no flight fits, so the price matters when something else is
minimized. The fastest flight the 200 kg allow, with the mass carried, is
23.3 days for 531 m/s, and the tanks are its binding limit at 0.076 days per kg:
each extra kg saves about 1.8 hours. Without the limit the fastest flight burns
707 kg. When the mass is not carried the solver cannot see the tanks, so a
flight that needs more fails the check after the solve, and the page says how to
make the tanks a limit instead.

#### The electric engine at constant power

An electric engine is limited by its power, not its propellant. Thrust $T$ at
exhaust velocity $v_e$ takes jet power $P = T v_e / 2$, so at a fixed power it
can push harder by throwing propellant slower, or push gently and very
efficiently. It burns propellant at $\dot m = T^2 / 2P$: half the thrust costs
a quarter of the propellant per second. Its propellant is therefore the thrust
energy, and the cheapest flight thrusts gently for a long time. One exact
consequence makes it easy to solve: with the thrust limit out of the way, the
best path does not depend on the mass at all, so the page first finds the
gentlest path for one engine, then lets the spacecraft get lighter along it.

The user sets the electrical power, the share of it that reaches the jet (Hall
thrusters reach about 60 percent) and the band of specific impulse the engine
can fire at, 1,500 to 3,000 s by default, a typical Hall thruster. The band is
what makes the answer an electric one. Thrust and specific impulse are tied by
the power, $T = 2 \eta P / (g_0 I_{sp})$, so at 3 kW and 60 percent the engine
pushes 0.245 N at 1,500 s and 0.122 N at 3,000 s; the page shows this range
under the band as it is typed. The lowest specific impulse is the largest
thrust, which the solver enforces (the thrust setting can only lower it). The
highest is a smallest thrust while firing, which the solver cannot yet hold,
since an engine that is either off or above a floor is not a smooth limit; each
answer is checked against it instead, and fails plainly if the engine would
have to throttle lower. Every electric result prints the specific impulse it
fired at, and its average: the one fixed exhaust velocity that would have
burned the same propellant.

The honest answer for the reference halo is a fail. At 0.245 N, a quarter of a
millinewton per kg, the engine cannot clear the keep-out zone from the marked
start, nor from the best point within 200 days, and the page says so with what
to try: leave at the best point, allow a longer flight, or add power. That is
the price of the zone for a low-thrust vehicle, not a flaw of the solver; it
pairs with the low-energy routes on the trade view, which need the zone gone.

*A high-thrust electric example.* With the band opened to 250 to 15,000 s and
the thrust capped at 1.41 N, the same reach as two 1 N thrusters on a diagonal,
the engine leaves at once: 70.0 kg against 102.9 kg for 1 N thrusters at
3,000 m/s. It fires from 260 s, a chemical engine's specific impulse, up to
8,000 to 12,000 s depending on the machine, and on average at 3,502 m/s, 357 s. No single real engine spans that
band, so this is an idealized engine, and the specific impulse beside the result
says so. Checked against a Hall thruster's 3,000 s ceiling, the same flight fails
plainly: it would have to throttle below 0.122 N. Its cost barely changes with
the flight time near the optimum, so the same 70.0 kg comes out anywhere from 65
to 78 days on different machines. Leaving at
the best point with 1 N, the solver reaches about 25 kg but stops short of a
converged answer that passes the optimality check. An electric solve is three
solves in a row and can take about six minutes, so the page gives it three
times the usual time limit.

#### With the Sun, on a date

The Earth and the Moon alone are the circular restricted three-body problem: a
model with no calendar, in which a flight on any date is the same flight. The
Sun breaks that. In the rotating frame it goes round once a synodic month,
29.5 days, backward, and its pull at the Moon's distance is about half a
percent of the Earth's, small but steady, so over weeks it tips a flight one way
or the other. *Model: With the Sun* flies the mission in the bicircular
four-body model: the same Earth and Moon with the Sun on a circle around them
(the [fidelity page](fidelity.md) explains it and its limits). The answer
without the Sun starts the solve with it.

Where the Sun is comes from the date. *Date at the marked start* is the date
when the spacecraft is at the orbit's marked start; the Sun's angle then is the
Moon's mean elongation, good to about six degrees, which is all this model
warrants. On 1 Jan 2027 it is 83 degrees: the escape needs 267.5 m/s and
108.5 kg over 51.6 days, against 264.6 m/s and 106.2 kg over 42.5 days without
the Sun, and passes. The answers nearly repeat every half month, since the
Sun's pull on the frame repeats every 180 degrees.

While a flight plays, a ray from the center of the Earth and the Moon points to
the Sun and turns with it, and the clock gives the date beside the day. With the
stars held still the ray barely moves, as the Sun would. The pitfall is to read
the date as a true ephemeris: the four-body model places the Sun, not the Moon,
so the Moon in this view is where the circular model puts it on any date. A
flight in the full ephemeris needs the engine to pose the escape in it, which it
does not yet do.

#### Holding the electric engine to its band

An electric engine at constant power can trade thrust for exhaust velocity, but
only within a band: below its lowest specific impulse it would need more thrust
than it has, and above its highest it cannot throttle down. By default the
page solves without the band's top and checks the specific impulse used after
the solve. *Hold the engine to its band inside the solve*, under advanced
settings, makes the solver keep to it: above the band's top the engine pulses,
on and off, at its smallest thrust, and the cost becomes the propellant itself.

The page holds the band in one more solve, started from the answer without a
top. A top below the band's floor cannot be posed; where the floor is no
higher than what the thrust alone allows, it is left to the thrust limit. If
the solve does not settle, the page says so in plain words and shows the
answer without the band, checked after the solve; it never falls back
silently. For the escape with 1.41 N and 1.8 W/kg of jet power, the band's
top of 29,400 m/s (3,000 s) is reached in one solve of about two minutes, the
band costing under a kilogram of propellant.

#### After the engine is off

An escape is judged where the engine stops, 1.5 million km out. Whether the
spacecraft then stays away is a separate question, and the answer depends on
the model. After every solve the page coasts the flight on for ten years from
its last burn, twice: in the model it was solved in, and in the other one (with
the Sun if it was solved without, and without if with). Each gets a pass, it
stays beyond the L2 point's distance, or a fail with the day it comes back.
The coast in the solved model is drawn on after the flight, dimmer, out to 3
million km.

The reference escape shows why both are there. Without the Sun it comes back
after 491 days: the circular three-body model conserves the Jacobi constant,
and this flight's value still lets it fall back in. With the Sun it stays away
for ten years, because the Sun changes that energy as it goes round. Neither is
the truth, which needs the full ephemeris; together they say the ending is
marginal, and the destination *Leave and stay out* exists for that. The
pitfall is to read one coast as a prediction: three-body coasts are chaotic, and
a coast is one sample of where the flight could go (the [fidelity
page](fidelity.md) says the same of its own table). About half a second.

#### If the engine stopped early

How much of the thrust does leaving need? Under the two coasts, the page
coasts the flight on again from four earlier points, as if the engine had
stopped there, each in both models. The points are spread evenly in time
from where the flight first passes the L2 point's distance (before that a
coast cannot be judged by whether it comes back past it) to just before the
end. A line for each model says the earliest stop from which the flight stays
away, and pressing a stop gives its two verdicts and draws its coast in
violet.

For the reference escape the two models disagree. Without the Sun the
vehicle comes back from every stop, after 499 to 524 days, as it does from
the end. With the Sun it stays away for ten years even when the engine stops
on day 10, 474,000 km out, a quarter of the way through the flight. The rest of
the thrust buys a margin the Sun does not ask for, in that sample. The same
pitfall holds as for the coasts above: each stop is one sample of a chaotic
flight, and the stops are a question to ask the design, not a cheaper design.
About two and a half seconds for the eight coasts.

#### In the full ephemeris

The circular three-body model and the four-body model with the Sun are both
idealizations: the Moon on a circle, the Sun on a circle. The full ephemeris is
the real thing, or as near as a model gets: the Earth, the Moon and the Sun
where JPL's DE440 puts them on the date, the Moon's orbit eccentric and tilted,
its distance from the Earth changing by 40,000 km over a month. When the
optional extra is installed (`pip install "orbitect[ephemeris]"`), the page
flies the answer's ending again in this model for ten years and gives it a
third pass or fail beside the other two coasts.

Two things make this possible. The first is a date: the ephemeris model is tied
to one, so the marked start's date places the bodies. The second is a way to
carry a state between the models. A state in the rotating frame is placed on a
date in the frame of the Earth and the Moon on that date: origin at their
barycenter, the x axis from the Earth to the Moon, the z axis along their
orbit's pole, and lengths scaled by their distance on that date (pulsating
units, which the [fidelity page](fidelity.md) explains). The same frame
turns the coast's inertial states back into rotating ones for drawing, date by
date, so the Moon stays in its place in the rotating view and the coast can be
drawn beside the others. Press *Draw* on any coast to see it.

For the reference escape on 1 Jan 2027 the ending stays away for ten years in
the full ephemeris, as it does with the Sun and unlike the circular model. A
return is judged by the L2 point's distance from the Earth's center here,
since the model's states are centered on the Earth, which differs by 4,700 km
from the barycenter. The pitfall is to read this as the escape solved in the
real system. The engine cannot yet pose the escape in the ephemeris model, so
this is a flight of the answer found without it, not a new answer, and the
page says so. About 3 s, and the model builds from the package in the
background; without the extra the page says the check needs it.

**Solved again in the real solar system.** The re-check above flies the
answer; *Solve it again in the real solar system*, under advanced settings,
solves it again. The engine carries the whole problem to the date: the same
vehicle and start, the keep-out zone moving with the Moon along its real track,
a floor of 100 km above the Earth, and the end the same distance from the
moving center of mass. The answer without the real system is the starting
point, and the new answer is shown beside it with its own pass or fail and can
be drawn. For the escape with one engine at 1.41 mm/s² within 50 days, on
1 Jan 2027: 212.9 m/s in 49.3 days, against 229.0 m/s in 39.9 days without the
real system, and both checks pass. The engine's own runs on other dates need
about 24 m/s more ([fidelity page](fidelity.md)): the date matters as much as
the model. It needs one engine that points anywhere, because limits on each
axis would turn with the stars, the plain escape from the marked start, and
the optional extra; it adds about ten minutes.

**The Moon's lumps.** The Moon is not a point. Its gravity is lumpy, with
mass concentrations under the old lava plains, and the field measured by the
GRAIL mission describes the lumps to fine detail. Their pull falls off fast
with distance: what matters at 100 km above the surface is negligible at
20,000 km. So for a start orbit that passes within 10,000 km of the Moon's
center, the page flies the start orbit for 30 days in the full ephemeris
twice, with the measured field to degree 20 and with the Moon as a point, and
reports the lowest height above the surface and how far apart the two flights
end up. The field is turned with the Moon by the IAU's rotation model, offline,
which is within 100 m at the surface of the true orientation. The field is GRGM1200A, from the GRAIL mission. The page and the solve document name both, so the approximation stays visible. The reference
halo passes 2,600 km from the Moon's center, 880 km above the surface, in the
circular model. Placed on 1 Jan 2027 in the full ephemeris it dips to 630 km
and stays above the surface for 30 days, and the field moves it up to 590 km
from the point-mass flight. Most of that is the orbit's own instability
growing a small difference, which is the point: near an unstable orbit, small
forces do not stay small. Under a second.

**Making a plan robust.** An optimal trajectory meets its goal with nothing
to spare, so the first thing that goes wrong breaks it: an engine 1 percent
weak, a start an hour late. *Make it robust*, under advanced settings for
thrusters or one engine, finds one thrust plan that still arrives across a
spread of errors you set: thrust off by a percentage, pointing off by some
degrees, a late start and an engine outage. The plan is flown as written,
with no corrections. Each case $s$ flies the same commanded control through
its own errors and must keep every limit,

$$
\dot x_s = f\bigl(t,\ x_s,\ w_s(t)\, G_s\, u\bigr), \qquad g(x_s(t)) \ge 0 ,
$$

with $G_s$ the thrust delivered and turned by that case's errors and $w_s$ zero
while its engine is out. The page uses the engine's first stage: fly the plan
in the extreme cases and a batch of random ones, draw each broken limit in by
the worst shortfall with a fifth to spare, and solve again until every case
keeps them. Both plans are then flown in 112 test cases. The page says how
many each survives, what the robust plan costs over the plan as solved, and
how much its worst case keeps in hand; *Draw* shows the robust plan with its
test flights faintly round it, and a table gives each case's pass or fail for
both plans. For the escape with the default spread (thrust 1 percent, pointing
half a degree, an hour late) the plan as solved survives 5 of 112 cases and
the robust plan all 112, for 7.1 percent more effort: 274.5 m/s in 46.7 days
against 264.6 m/s in 42.5. About five minutes. Pitfalls: open loop is the
pessimistic case, since a real spacecraft navigates and corrects; 112 cases
are a sample, not a proof; and a low-energy route cannot be made robust this
way, because it multiplies a small error a thousandfold. The second stage,
every worst case in one solve, can lower the price but did not for the escape
and can take a quarter of an hour, so the page leaves it out. Reference:
Calafiore and Campi, "The scenario approach to robust control design", *IEEE
Transactions on Automatic Control* 51 (2006).

**The least thrust a flight needs.** Some escapes cannot be flown below a
certain thrust, however long they are given. Leaving the reference halo past
the 62,112 km keep-out zone is one: the orbit carries the spacecraft back
inside the zone within days, so it must push itself clear in the first week.
When the electric engine finds no trajectory, the page asks the engine for
the least thrust the same escape needs, with the thrust level a constant the
solver chooses and minimizes,

$$
\min_{\kappa,\, w(\cdot)} \ \kappa \qquad \text{with} \qquad u = \kappa\, w ,\quad |w| \le 1 ,
$$

under everything else in the problem. It is found with the point of
departure free and at most 50 days: a free start can only lower the thrust
needed, so the answer is a true "at least" for the marked start too, and the
level is set in the first week, so more days do not buy it down; posed that
way it takes half a minute. The message then says what it needs
beside what the engine has, how long it runs flat out, and what lowers it: a
smaller keep-out zone or a lighter spacecraft (the level is a thrust per
kilogram), or more power. *Draw the least-thrust flight* shows that flight,
amber where the engine is flat out. Pitfalls: the level is found on a
constant mass, slightly on the safe side, because with the mass in the model
the cheapest way to a low level is to burn propellant only to grow lighter;
and it is a local answer from its seed, so a route of another shape may need
less. The default spacecraft's Hall thruster gives 0.245 N on 1,000 kg, and
the engine's own runs put this escape at 0.526 N, flat out for 5.7 days.
Reference: Bryson and Ho, *Applied Optimal Control* (1975), section 3.4.

**In the Sun or in shadow.** A spacecraft behind the Earth or the Moon is in
its shadow, and an engine that runs on solar power has no power there. Under
every answer the page says whether the flight ever passes into shadow, for
how long in all, the longest pass and when the first begins, and the 3D view
draws the coasting flight darker where it is in shadow. The Sun is placed by
the date at the marked start, as in the solve with the Sun, and each body
casts a shadow cone. The share of sunlight at a point is 1 in full light, 0 in
the umbra, and rises smoothly across the penumbra, the partly lit ring where
the Sun's disk is only partly hidden; a point below one half counts as in
shadow. Pitfalls: the edge of the shadow is smoothed to at least 10 km so a
solver can work with it, so a pass of a few minutes can come out a little
long; and the date matters, since the Sun goes round the rotating frame once
a month. Leaving the reference halo on 1 Jan 2027 the flight never passes into
shadow. Leaving the low lunar orbit with a 1,800 km zone it passes behind the
Moon five times, 3.3 hours in all, the longest 2.2 hours. Reference: O.
Montenbruck and E. Gill, *Satellite Orbits* (2000), section 3.4, on
shadow models.

**The low-energy baseline, and looking for a cheaper route.** A solver finds
a local optimum: the cheapest answer near where it started, not necessarily
the cheapest there is. Three-body motion is unstable, and the cheapest
trajectories often ride that instability with a tiny burn and a long coast.
So under every answer the page now gives the low-energy baseline: the
smallest single burn, along or against the velocity, that reaches the goal by
coasting, with every limit in force, or that none does. It tries burns of 0.5
to 50 m/s at eight places on the orbit, flying each for the longest flight
allowed, and takes 10 to 30 s. With the 62,112 km keep-out zone none
reaches the goal: the zone shuts the low-energy route. Without it, the scan
and the departure map find routes of under a metre per second.

*Look for a cheaper route* goes further. It solves the same flight again
from eight random single-burn starts (multi-start), then disturbs the
cheapest answer found and solves again from there, moving to the new answer
only if it is cheaper (basin hopping). It lists the distinct answers,
cheapest first, with how often each was found, and draws any of them on
request. With a keep-out zone the random starts are flown without it and the
solver puts it back, since no single burn survives it. Each solve has 150 s.
A start that runs out of time is not an answer, and a cheaper route may lie
behind it, so the page says how many did: "2 of 8 starts ran out of time; a
longer search may find a cheaper route". *Search longer* then runs the same
search with 300 s a solve, which can take twice as long. From the low lunar
orbit with a 1,800 km zone, the start that finds a cheaper departure, 302.9
m/s, needs about 145 s on an idle machine, so under load the default search
can miss it; the longer search gives that start room to finish. The default stays at 150 s so that
most searches stay within half an hour. Pitfalls: a search says what the
solves it made found, not that nothing cheaper exists; a solve that runs out
of time is not counted as an answer; and it takes up to half an hour, or an
hour searching longer. For the escape the engine's own runs find the answer above the
cheapest, and the one found most often, with the zone; without it, an answer
over 90 percent cheaper. Reference: D. J. Wales and J. P. K. Doye, "Global
optimization by basin-hopping", *Journal of Physical Chemistry A* 101
(1997), as the engine's [search page](search.md) cites.

**An engine that cannot throttle.** Many engines are on or off: a small
thruster or a cold-gas jet has one thrust, not a dial. *The engine cannot
throttle*, under advanced settings for one engine that points anywhere, solves
the answer again that way. The thrust is then $u = \omega(t)\,T\,d$ with
$\omega \in \{0, 1\}$, a choice at every instant that a gradient solver cannot
take directly. The engine makes it one in three steps:

1. *Relax.* Let the throttle take any value from 0 to 1. Its optimum cannot
   cost more than any on-or-off answer: it is a lower bound.
2. *Round.* On a grid of cells, switch on whenever the thrust owed so far
   exceeds the thrust given by half a cell,
   $$
   \omega_k = 1 \quad\text{if}\quad \sum_{j \le k} a_j h_j - \sum_{j<k} \omega_j h_j \ge \tfrac12 h_k ,
   $$
   with $a_k$ the throttled answer averaged over cell $k$ of length $h_k$.
3. *Time the switches.* Each stretch on or off becomes a phase whose length
   the solver chooses, with only the thrust's direction free.

The page shows the on-or-off delta-v beside the throttled one, what switching
costs over that bound in percent, how many times the engine switches and how
long it burns, with its own pass or fail; *Draw* shows the switched flight,
amber where the engine is on. Pitfalls: a fuel-optimal answer is nearly always
on or off already, so the two usually agree and the page says so; switching
costs something only where the throttled answer holds the thrust back, as
under a constraint. For the escape at 1.41 N within 50 days the throttled
answer burns for 1.87 days and coasts, and on or off it is the same flight, one
switch and the same 229.0 m/s, in about a minute and a half more. It is the
Earth and the Moon alone, and live only: the demo's default spacecraft has
thrusters on each axis. Reference: Sager, Bock and Diehl, "The integer
approximation error in mixed-integer optimal control", *Mathematical
Programming* 133 (2012).

**The Moon's measured gravity in the solve.** The check above flies the start
orbit with the lumps; *The Moon's gravity*, under advanced settings, puts them
into the solve itself. Choose a degree and the answer is solved again with the
GRAIL field to that degree, started from the answer for a point Moon, and shown
beside it with its own pass or fail and the closest pass above the surface.

Here the field sits in the rotating frame, which is what makes it cheap enough
for every solver. A Moon that keeps one face to the Earth does not turn in that
frame, so its field is a fixed function of position:

$$
\mathbf{a}(\mathbf{r}) = \nabla U\bigl(R^{\mathsf T}(\mathbf{r} - \mathbf{r}_M)\bigr),
\qquad
U = \frac{\mu_M}{\rho}\sum_{n=2}^{N}\sum_{m=0}^{n}
\Bigl(\frac{R_M}{\rho}\Bigr)^{n} \bar P_{nm}(\sin\phi)
\bigl(\bar C_{nm}\cos m\lambda + \bar S_{nm}\sin m\lambda\bigr),
$$

with the Moon at $\mathbf{r}_M = (1-\mu, 0, 0)$ and $R$ holding its axes
fixed: the first toward the Earth, the third along the orbit's normal. $N$ is
the degree. Each term falls off as $(R_M/\rho)^{n+2}$, so the higher the
degree, the faster its pull fades with distance: at 60,000 km above the
surface the whole field is under a millionth of the point Moon's pull, and at
100 km it changes a low orbit's lowest point by kilometres. Two pitfalls. The
fixed axes leave out the librations, about 8 degrees each way, and the tilt of
the Moon's equator, so this is for design; the re-check above uses the turning
Moon. And a low degree is a shape, not the Moon: near the surface, check the
answer at a higher degree before trusting it. The cost grows with the square
of the degree, so the choices are 4, 8 and 16. Reference: Lemoine et al.,
"GRGM900C", *Geophysical Research Letters* 41 (2014).

For the escape at degree 4: 264.5725 m/s against 264.5726 for a point Moon,
both checks passing, about a minute. Its closest pass is 60,000 km above the
surface, where the lumps are nothing. A solve started from the point Moon's
answer can settle on another route instead, most often when the keep-out zone
is small and the flight passes low: with a 5,000 km zone the point Moon's
answer passes 3,260 km above the surface for 39.2 m/s, and the solve with the
field settled 44,600 km up for 227.8 m/s. The page then says it took another
route, so that the change is not read as what the field costs. It is the
Earth and the Moon alone, without the band held.

#### When to leave

The same escape costs different amounts on different days, because the Sun
and the Moon's eccentric orbit are in different places as the vehicle climbs
out. *When to leave* shows the one-engine escape solved in the real solar
system for eight departure dates across a month, every four days: delta-v
against date, a dashed line at the answer without the real system, the
cheapest date ringed, and a cross for a date the solver did not settle on. A
cross is not a cost, only an answer not found. Each date takes six to twenty
minutes, so the month is computed once and shipped; with the extra installed,
*Sweep this flight instead* runs the same sweep for the flight on the form, in
about an hour. On the engine's own sweep the date moves the cost by 84 m/s, more
than the change of model does: from 204 m/s on 5 January to 288 on 17 January,
against 229 without the real system.

#### A second opinion

*Check the answer again by the indirect method* solves the flight a second way.
The direct method chooses the thrust at every mesh point. The indirect method
integrates the state together with its costates, the prices of each state in the
cost, and lets Pontryagin's principle set the thrust from them, then tightens a
smoothed thrust law to the exact on-or-off one. Two different methods reaching
the same cost is strong evidence the answer is right. The indirect method does
not cover a trajectory that touches a path constraint, such as the keep-out
zone, nor a free point of departure or minimum time, and the reference escape
touches the zone, so there the page says plainly that it does not apply. Where
it applies, as on a short transfer between nearby states, the two agree to a
thousandth.

#### The engine, the cost and the mass

Three choices change the problem itself, not just its numbers.

*Instant burns* model an engine that burns in an instant, as a chemical one nearly
does. The thrust can then be as large as it likes, so leaving at once costs the
least it can: it is the floor under every direct answer. For the reference escape
it is one burn of 163.6 m/s against 264.6 for 1 N thrusters.

*What to make as small as possible* is the cost. Propellant is the delta-v,
$\int |u|\,dt$ summed over the axes for thrusters. Thrust energy,
$\int |u|^2\,dt$, favors gentle, long burns over short, hard ones: the right
measure for an engine whose limit is its power. Flight time asks for the fastest
way out whatever it costs. The three answers differ, and the page shows each one's
delta-v, propellant and days side by side with the default's.

*The spacecraft gets lighter as it burns* adds the mass to the state, with
$\dot m = -\sum_i |T_i| / v_e$ for a thruster on each axis, so the same thrust
gives more acceleration as the tanks empty. The propellant is then what the
dynamics burned. For the reference escape: 102.9 kg and 244.0 m/s, against
106.2 kg and 264.6 m/s with the mass held fixed. The delta-v is the path's, the
integral of the acceleration's size; the propellant follows the thruster effort,
308.7 m/s here, because each axis that fires burns its own.

| Choice, reference escape | Delta-v | Propellant | Flight | Checks |
| --- | --- | --- | --- | --- |
| Thrusters, propellant (default) | 264.6 m/s | 106.2 kg | 42.5 days | pass |
| Instant burns | 163.6 m/s | 53.1 kg | 37.5 days | pass |
| One engine, leaving at the best point, 50 days | 135.9 m/s | 44.3 kg | 38.0 days | pass |
| Thrusters, thrust energy | 272.5 m/s | 137.0 kg | 120.0 days | pass |
| Thrusters, flight time | 2,126.1 m/s | 707.0 kg | 14.2 days | pass |
| Thrusters, getting lighter | 244.0 m/s | 102.9 kg | 42.6 days | pass |
| Thrusters, flight time, getting lighter, 200 kg in the tanks | 531.1 m/s | 200.0 kg | 23.3 days | pass |
| Electric engine, 3 kW at 60 percent, 1,500 to 3,000 s | none: 0.245 N cannot clear the zone | | | fail |
| High-thrust electric, 3 kW, 250 to 15,000 s, up to 1.41 N | 254.1 m/s | 70.0 kg | 65 to 78 days | pass |

Leaving and staying out is harder: with instant burns no trajectory is found, and
with the mass carried it runs past the time limit. The page says so in plain
words.

*One engine that points anywhere* has its thrust limited in size rather than
along each axis, and its propellant follows the delta-v. From the marked start
of the reference halo a 1 N engine has no way out past the keep-out zone: that is
a result, not a failure of the solver (the [escape page](escape.md), "One engine
and a free start"). Leaving at the best point on the orbit, within 50 days, it
needs 135.9 m/s and 44.3 kg in 38.0 days and passes, in about a minute.

### What you get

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
106.2 kg and 42.5 days, with every check in both reports passed. The propellant
follows the thruster effort, 337 m/s, not the path's delta-v: a thruster on each
axis burns on each axis it fires, and the page says so under the numbers. Letting the solver choose where to
leave the orbit brings it down to 156.9 m/s. Seven of the nine start orbits solve,
in 10 seconds to 2 minutes. The low lunar orbit and the butterfly orbit pass inside the
default keep-out zone, and the engine does not yet find a way out for them; the
viewer says so instead of showing a wrong answer.

## Browse orbits

![The southern L2 halo family as a ribbon of 41 orbits, colored by stability, with a near-rectilinear halo orbit chosen: 6.47 days a lap, 2,709 km from the Moon's center, unstable, inside the keep-out zone](images/viewer_family.png)

The second tab shows a whole family of periodic orbits at once, as a ribbon: one
thin line per orbit, with the chosen one drawn bold.

- **Family of orbits.** All 42 Earth-Moon families of
  [JPL's catalog](orbits.md), under plain headings: around L1, L2, L3, L4 and L5,
  around the Moon, and in step with the Moon (the resonant orbits). The viewer
  opens on the southern L2 halos, which run from beside L2 into the
  near-rectilinear halo orbits over the Moon's pole.
- **Along the family.** The bar at the bottom slides from one end of the family
  to the other, by [distance along the family](families.md), and the view follows
  the orbit nearest the handle. The arrow keys step one orbit at a time.
- **Color is stability.** Green orbits are stable: a small error in position or
  speed stays small. The rest run from yellow to magenta by how fast an error
  grows, and the panel says it in days: "a small error grows tenfold every
  4.9 days". An orbit that is unstable only over years is called nearly stable.
- **Two checks on every orbit**, each a plain pass or fail:
  - *Stays outside the keep-out zone.* The orbit's closest pass of the Moon's
    center against the zone's radius. Orbits that enter the zone are drawn faded,
    in the view and on the bar, and the panel counts how many of the family stay
    outside.
  - *Clears the Moon's surface.* Some catalog orbits pass below it; the viewer
    says so instead of drawing them as if they could be flown.
- **Orbits from.** JPL's catalog, or the model. For the 23 families the engine can
  build from first principles (Lyapunov, halo, butterfly, distant retrograde and
  resonant), *The model* follows the family from nothing but the equations of
  motion. That gives more orbits, 60 unless asked otherwise, and finds the
  family's branch points.
- **Branch points.** A computed family is marked where its stability changes:
  diamonds on the bar, and in white on the ribbon the orbits where another family
  leaves. The panel lists each one with where it is and what leaves there. Slide
  onto one, or press its diamond, and the panel offers *Show this family*.
- **Advanced.** The keep-out radius (62,112 km by default; moving it recounts at
  once, with nothing recomputed), the Jacobi constant, the stability index and
  the growth of an error per lap.
- **Two views.** With the Moon held still each orbit is a closed loop. With the
  stars held still the chosen orbit is drawn for one month: it no longer closes,
  and follows the Moon around the Earth.

A link can point at a family: `#orbits/dro` opens the browser on the distant
retrograde orbits, `#orbits/halo-l2-s/computed` on the southern L2 halos followed
from the model, and `#orbits/halo-l2-s/computed/2` on the family that leaves them
at their third branch point.

On the southern L2 halos this shows the family-level result of the
[families page](families.md) at a glance: all 41 orbits are faded, because every
one of them enters the 62,112 km zone.

### Between the orbits found

A family computed from the model is a continuous curve of orbits; the walk only
stops at some of them. Let go of the slider between two of those orbits and the
viewer asks the engine for the orbit exactly there (`family.member`); type a
period under *Go to the orbit with a period of* and it finds every orbit of the
family with that period (`family.at`). Either takes about half a second once the
family has been followed, and the new orbit takes its place in the family, marked
"found between the walk's orbits", with all its numbers and checks. The demo has
only the orbits it was built with, and says so.

### Where a family branches

![The butterfly orbits, in red, leaving the southern L2 halos, in grey, at the white orbit where the two families meet](images/viewer_branch.png)

Followed from the model, the southern L2 halos have three branch points, the ones
the [families page](families.md) works out: a turning point at 10.56 days, where
the family doubles back and nothing leaves, and period doublings at 9.61 and 6.09
days. At a period doubling a family of orbits that take two laps to close leaves
the family. The last one is among the near-rectilinear halo orbits, 120 km above
the lunar surface, and what leaves there is the butterfly family.

*Show this family* follows it. The new family is drawn in color against the one it
left, in grey, with the orbit where they meet in white: the butterflies start on
that halo orbit, lapping it twice in 12.18 days, and open into two wings as the
slider moves on. The new family has branch points of its own, and they can be
followed the same way. *Back to L2 halo orbits, southern* returns.

Following a family takes from ten seconds to a minute or two, with progress on
the way: each orbit as it is found, then the search for branch points, then each
orbit as it is measured. The same from an L2 Lyapunov orbit: its first branch
point is where the halos leave the plane.

### Where an orbit leads

![The trajectories that drift off a near-rectilinear halo orbit with no thrust, in a 3D view: grey ones still nearby after 120 days, blue ones leaving the Earth-Moon system](images/viewer_tubes.png)

An unstable orbit has trajectories that leave it and trajectories that arrive at
it with no thrust at all: its tubes, or invariant manifolds, which the
[families page](families.md) explains. *Show where this orbit leads* flies them
for the chosen orbit, from 24 points round it on both sides, each for up to 120
days.

- **Leaving it, or arriving at it.** The two tubes. Arriving trajectories are
  followed backward in time.
- **How each one ends**, counted in a table with two columns, with the keep-out
  zone and without it, so the price of the zone is on screen: leaves the
  Earth-Moon system (1.5 million km out, the same goal as a planned flight),
  still nearby when the time is up, enters the keep-out zone, hits the Moon or
  the Earth. The trajectories are colored the same way. Moving the keep-out
  radius recounts at once: the flights are flown without a zone and each carries
  its closest pass of the Moon.
- **Where a small burn does most.** Arrows round the orbit point the way a small
  burn should go and are longest where it does most, with the best place marked
  and said in a sentence.

For the 6.5-day near-rectilinear halo orbit of the picture: with the 62,112 km
zone all 48 trajectories end inside it, because the orbit itself goes there.
Without the zone 7 leave the Earth-Moon system for nothing, 39 are still nearby
after 120 days and 2 hit the Moon. A small burn does most at the closest pass of
the Moon, along the direction of travel. A stable orbit has no tubes, and the
viewer says so.

Each trajectory is drawn from where it has moved 1,000 km off the orbit; until
then it is the orbit, lap after lap.

### In the real solar system

An orbit from the catalog repeats exactly only with the Earth and the Moon
alone. With the Sun, or with the Moon's real, eccentric orbit, it no longer
closes. *In the real solar system*, under each orbit in the browser, carries
six revolutions of it into a model with the Sun, or into JPL's DE440 on a date
when the optional extra is installed, and draws the result beside the
original with how far it moved.

**The idea.** The orbit is laid down as a chain of states, three a revolution,
starting at the far point. In the new model the arc flown from one node no
longer arrives at the next, and the gaps are the defects

$$
F_k = \varphi(t_k \to t_{k+1};\, X_k) - X_{k+1} .
$$

Newton's method closes them, using each arc's state transition matrix for the
slope. There are more unknowns than gaps, so of all the corrections that close
them it takes the one that keeps the chain nearest the original orbit. With the
Sun its mass is raised in two steps; into the ephemeris each node is placed on
its date in the rotating frame of the real Earth and Moon, and the chain is
grown a stretch at a time. The page says whether the arcs join (PASS when
every gap is below 4 cm), how far the orbit moved to stay continuous, and the
size of the largest gap left.

Pitfalls: continuous is not lasting, since an unstable orbit leaves soon after
the last node, and keeping it there is station-keeping; and the answer depends
on the date, because the Sun and the Moon's eccentricity enter with it. The
first halo of the L2 family carried with the Sun from 1 Jan 2027 joins to
micrometres and moves up to 9,100 km; the Gateway's 9:2 orbit moves 2,200 km
with the Sun and 8,000 km in the ephemeris, in 6 and 14 s. Reference: Dei Tos
and Topputo, "Trajectory refinement of three-body orbits in the real solar
system model", *Advances in Space Research* 59 (2017), as the engine's
[fidelity page](fidelity.md) cites.

### Where it can never go

A coasting spacecraft in the three-body model keeps one number fixed, its
Jacobi constant. In the frame that turns with the Moon, with positions and speeds
in the model's units,

$$
C = 2\Omega(x, y, z) - v^2, \qquad
\Omega = \tfrac{1}{2}(x^2 + y^2) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2},
$$

where $r_1$ and $r_2$ are the distances to the Earth and the Moon. So
$v^2 = 2\Omega - C$, and since a speed squared cannot be negative, wherever
$2\Omega < C$ the spacecraft can never be. The edge of that forbidden region, where
the speed would be zero, is the zero-velocity surface. A higher $C$ means less
energy and a larger forbidden region.

The region changes shape only at the libration points, its gateways. As the
energy rises the way between the Earth and the Moon opens at L1
($C = 3.1883$), the way out past the Moon at L2 (3.1722), the way out on the far
side of the Earth at L3 (3.0121), and below 2.9880 nothing in the plane of the
Moon's orbit is forbidden. That is why a halo orbit around L2 can leave for
nothing: at its energy the L2 gateway is already open.

*Show where it can never go* draws the region at the chosen orbit's energy: a
faint shell for the surface and a line for its edge in the plane of the Moon's
orbit, with each gateway said open or shut. The energy slider below it moves the
region through every shape, with the gateways marked, and *Back to this orbit's
energy* returns to the orbit's own. Choosing another orbit keeps it on show at
that orbit's energy. A line says what is reachable without adding energy, from
"only the region around the Earth, or the one around the Moon" with every gateway
shut to "everywhere in the plane of the Moon's orbit" with all of them open, and
in the 3D view each libration point's label says whether its gateway is open or
shut.

A solved flight offers the same region at its own energy, under the numbers:
*At the start*, the energy of the orbit it leaves, and *After the last burn*,
the energy it coasts away with. The second tells a sealed escape from an open one
at a glance: sealed, the L2 gateway is shut behind the spacecraft and the
forbidden region closes the way back in; open, the gateway stays open. That is a
three-body result: with the Sun's pull the energy is no longer kept, and the long
coast check takes over when the viewer brings the Sun in.

Three cautions. The region is a bound, not a route: an open gateway means the way
is allowed, not that a coast takes it, which is what the tubes show. It is drawn
only in the view that turns with the Moon, because in the other the bodies move
and the constant does not hold. And a burn changes $C$, so for a powered flight
it is the region of the coast after the last burn. Koon, Lo, Marsden and Ross,
*Dynamical Systems, the Three-Body Problem and Space Mission Design* (2011),
chapters 2 and 3, tell the whole story.

### Free transfers across the Moon

An unstable orbit around L1 has trajectories that leave it with no thrust, and
an orbit around L2 with the same Jacobi constant has trajectories that arrive at
it. If the two tubes meet, a spacecraft can coast from one orbit to the other for
nothing. Finding where they meet in six dimensions is hard; finding it on a plane
is not. Cut both tubes with the plane through the Moon, perpendicular to the
Earth-Moon line, and note two numbers at each crossing: where it crosses, as a
distance from the Moon along the Moon's path ($y$), and how fast it moves along
that path ($\dot y$). That plot is a Poincaré section. Each tube becomes a closed
curve on it, and each point where the two curves cross is a transfer.

For a planar orbit two numbers are enough: on the plane $x = 1 - \mu$ with
$z = \dot z = 0$, the Jacobi constant fixes the last one,

$$
\dot x = \pm\sqrt{2\,\Omega(x, y) - C - \dot y^2},
$$

and the sign is the direction of crossing. Two trajectories with the same $C$
that share $y$ and $\dot y$ on the plane share the whole state, so they are one
trajectory. For a halo orbit the section shows a slice of four numbers, and the
engine matches all four.

*Find free transfers to the L2 Lyapunov orbits* (or to the L1 ones, or between
the northern or the southern halos) shows on an orbit of a family that has a
partner across the Moon. It computes the partner orbit with the same Jacobi
constant from the model, cuts both tubes, refines every crossing into a transfer
(`find_connections`) and then flies each one in one piece from its start, with no
burn, as its own check. The section is drawn as a plot: teal for the trajectories
leaving this orbit, pink for those arriving at the other, a ring for each
transfer. Pressing a ring or a row chooses that transfer in the 3D view, in both
frames.

For orbit 9 of the L1 Lyapunov orbits computed from the model, with a Jacobi
constant of 3.148: two free transfers to the L2 Lyapunov orbit, of 28.4 and 28.5
days, both flown in one piece to within 50 m. They pass 16,700 and 32,900 km from
the Moon's center, so with the 62,112 km keep-out zone there are none: the zone's
price is the whole of the free route. At 3.157, one orbit back, the two tubes do
not meet at their first crossing of the plane, and the viewer says no free transfer
was found and lists the closest approaches as fails.

Pitfalls. The two orbits must share the Jacobi constant exactly, which is why the
partner is computed and not picked from a list. The plane through the Moon is the
right section only for orbits on either side of it; the search is offered only
there. And the transfer leaves its orbit 20 km off it and arrives 20 km off the
other: an exact connection takes forever, since it leaves and arrives only in the
limit. Koon, Lo, Marsden and Ross (2011), chapter 4, is the reference.

Each orbit's checks now include its own: flown in the model for one period, it
comes back to where it began, within 1 km. Every orbit of the catalog and of the
atlas passes by many orders of magnitude; the check is there so that one that does
not would say so.

## Compare routes

![One chart of delta-v and propellant against flight time for leaving the reference halo: two direct exits near 250 m/s, two instant burns near 160, and without the keep-out zone a falling line of small burns down to 0.0007 m/s at 150 days](images/viewer_trade.png)

A design question has a trade for an answer, not a number. The third tab puts
every kind of answer the engine has for one trip on one chart: delta-v on the
left axis, the same axis in propellant for the chosen spacecraft with one
engine on the right, and flight time along the bottom. Thrusters on each axis
burn more than their delta-v suggests, on each axis they fire, so each of their
points carries its own propellant in the list. The delta-v axis is logarithmic, because the
answers span six orders of magnitude. The trip, the spacecraft and the keep-out
zone are the ones set under Plan a flight.

Five kinds of answer, each looked for with the zone (filled points) and without
it (hollow points):

| Kind | What it is | Checked by |
| --- | --- | --- |
| Direct, thrusting | Leave at once under the spacecraft's own thrust, optimized | Flying it, and Pontryagin's conditions |
| Direct, one instant burn | The same for an engine that burns in an instant: the least that leaving at once can cost | Flying it, and Pontryagin's conditions |
| A small burn, then a long coast | One small burn found by a scan and shrunk for each limit on flight time, then weeks of coasting on the orbit's instability | Flying it. Not optimized |
| A small burn, optimized | The scanned burn for the shortest limit, made as small as it can be by multiple shooting | Flying it, and its own first-order measure of optimality |
| A small burn, aimed | The same route with the burn worked out from the orbit's unstable manifold | Flying it. Not optimized |

Every point has a pass or fail and says what was checked. Pressing a point, on
the chart or in the list, shows its delta-v in m/s, its propellant in kg or
grams, its flight time in days, the verdict and how the trip is flown. A kind
with no answer says why.

For the reference trip, leaving the L2 halo with a 1 N, 1,000 kg spacecraft:

| Kind | With the 62,112 km zone | Without it |
| --- | --- | --- |
| Direct, thrusting | 264.6 m/s, 106.2 kg, 42.5 days | 227.8 m/s, 78.6 kg, 57.6 days |
| Direct, one instant burn | 163.6 m/s, 53.1 kg, 37.5 days | 149.2 m/s, 48.5 kg, 49.0 days |
| A small burn, then a long coast | none: all 224 burns tried end in the zone | 5.0 m/s in 56 days, 2.0 in 79, 0.5 in 94, 0.08 in 138 |
| A small burn, optimized | none: no scanned burn to start from | 3.23 m/s in 55.8 days, a local optimum |
| A small burn, aimed | none: all 60 trajectories that leave the orbit enter the zone | 0.095 m/s in 100 days, 0.014 in 118, 0.0007 in 150 |

Multiple shooting turns the 60-day scanned burn of 5.0 m/s into 3.23 m/s for the
same 55.8 days, cut into 7 arcs short enough for the solver to trust: one burn at
the closest pass of the Moon, where the manifold says a burn is worth most. A
shooting solution has no costates, so Pontryagin's report cannot check it;
instead the chart shows the solver's own first-order measure, 7.4e-5 here, which
is zero at a local optimum (the [guide](guide.md) explains both of its parts).
It adds about two and a half minutes to the trade.

### An aimed burn with the Sun

A burn aimed by the unstable manifold is worked out in the circular
three-body model, where the halo repeats forever and a burn of a millimetre per
second is enough to leave it. The real halo has the Sun beside it. So each aimed
burn is flown again, the same burn at the same time, in the four-body model
with the Sun placed by the trip's date, and gets a second pass or fail under
its point: does it still arrive within the same flight time?

The answer for the reference trip is a lesson in reading a pass. On 1 Jan 2027
every aimed burn arrives with the Sun, in 71 to 83 days. But the same orbit
flown with the Sun and no burn at all also arrives, in 71.3 days. The Sun's pull
moves a vehicle on the halo thousands of times farther than such a burn does
(the [fidelity page](fidelity.md) measures it), so with the Sun the halo is no
longer an orbit that repeats, and the vehicle drifts away on its own. The
page flies that no-burn baseline too and says so whenever it arrives: "the Sun,
not the burn, decides this route". The pitfall is to take the pass as proof
that the aimed burn works in the real system. It shows the opposite: a route
for the real system has to be designed from the halo's counterpart with the
Sun, which is Phase 5's open work. About a second for each burn.

### Where the flight is cut into arcs

Multiple shooting flies the trajectory as a chain of arcs and asks the solver to
join their ends. Each arc is integrated from its own starting state, so a change
at that start reaches its end multiplied by the arc's sensitivity: the largest
singular value of its state transition matrix,
$\sigma_{\max}\big(\Phi(t_{k+1}, t_k)\big)$. On an unstable orbit that grows
about tenfold every few days, and by much more through a close pass of the Moon.
An arc that is too sensitive makes the solver's linear picture of it wrong, and
it fails to join the ends. `shooting_mesh` therefore cuts the flight wherever the
growth since the last cut reaches a limit, a thousandfold by default, and also
where the thrust turns on or off. The arcs come out short where the flight is
sensitive and long where it is calm.

Under *Advanced settings* in the trade view, *How finely multiple shooting cuts
the flight* sets that limit: a hundredfold (finer, more arcs, more reliable,
slower), a thousandfold (standard) or ten thousandfold (coarser). Pressing the
optimized point shows a strip of its arcs along the flight, alternately shaded,
and one sentence on how many there are and how long. The pitfall is to read
the arcs as burns: they are only where the solver checks the path, and the burn
is wherever the point's details say it is. The [guide](guide.md) describes
`shooting_mesh`; Betts (2010), chapter 3, is the reference for direct shooting.

That is the whole story of this trip on one screen. Among direct exits the zone
costs 14 to 37 m/s. Its real price is the bottom two rows: with the zone there is
no low-energy way out of this orbit at all, and without it leaving costs
fractions of a gram, paid for in months. These are the values of the
[escape page](escape.md), reproduced by the viewer's own adapter.

Three cautions the chart also states. The low-energy points are flown, not
optimized, and each is a burn that works, not the least that could. With no zone
the direct solves need a gentle start: the zone is shrunk in steps and then
removed, and for the instant burn the answer shown is the one with the zone
shrunk to 40,373 km, which the flight stays 10,000 km clear of, so the zone does
not shape it. And a trade is several solves and searches in a row: about eight
minutes for this trip, with progress on the way and up to fifteen allowed.

## Earth orbits

The fourth tab leaves the Moon behind. Close to the Earth one body's pull
dominates everything else, and the motion is the two-body problem: ellipses
that repeat, with a few exact formulas for moving between them. The tab lays
out every way between two circular orbits in the same plane, such as low Earth
orbit at 400 km and the geostationary orbit at 35,786 km, as a trade of
delta-v and propellant against time.

| Option | What it is | Delta-v, 400 km to geostationary | Time |
| --- | --- | --- | --- |
| Hohmann | One burn to stretch the orbit into an ellipse that touches the second, half a turn of coasting, one burn to round it off | 3,854 m/s | 5.3 hours |
| Bi-elliptic | Three burns: out to a far point (twice the second orbit's radius here), back in to the second | 4,177 m/s | 1.5 days |
| Spiral | An electric engine pushing gently along the velocity for the whole way, by Edelbaum's formula: the difference of the two circular speeds | 4,594 m/s | 5.3 days at 10 mm/s², 53 days at 1, 532 days at 0.1 |

The spiral needs the most delta-v and still burns the least propellant: 229 kg
of a 1,000 kg spacecraft at 1,800 s against 707 kg for the Hohmann transfer at
320 s, because an electric engine's exhaust is more than five times faster. That
is the trade the page is for: propellant against time and kind of engine. The
bi-elliptic transfer only beats the Hohmann one when the second orbit is more
than about 12 times the first's radius, and then by little and slowly. The
pitfall is to take the formulas as flights: Hohmann's burns act in an instant,
and a spiral's formula holds only for thrust small beside gravity. *Solve and
check each option* solves every option as an optimal control problem, flies it
and checks it against the conditions for a local optimum, and shows a pass or
fail with how far it lands from its formula. That takes a few minutes; the
closed forms are instant.

The drawing is seen from above the orbits, centered on the Earth and fixed to
the stars: the two orbits dashed, every option faint and the chosen one bright.
A spiral at 0.1 mm/s² winds round more than 3,000 times, so it fills a ring.

**A quick preview.** Under the table the page flies the Q-law at the
strongest spiral's thrust, 10 mm/s²: a steering law that at each moment points
the thrust where the distance to the target orbit, measured in time, falls
fastest. It is not an optimum. From 400 km to geostationary it takes 4,752 m/s
and 8.5 days against Edelbaum's 4,594 m/s and 5.3 days, because it fades its
thrust as it nears the target. What it gives is a path that gets there, for
any target, in about a second: the starting guess a solve of many
revolutions needs. *Draw the preview* draws it.

**Meeting a target.** Reaching an orbit is not the same as reaching a
spacecraft on it. The second chart is a porkchop plot: for a target that starts
a set angle ahead on the second orbit, each cell is the delta-v of the two burns
that meet it, by how long the vehicle waits before leaving (across) and how
long it flies (up). Lambert's problem gives each cell: the one orbit through
two points in a given time. The cheapest cell, ringed, is the Hohmann transfer
again, 3,856 m/s, met when the target has come round to the right lead; flying
faster or slower than half an ellipse, or leaving at the wrong moment, costs
more, shown darker. A 48 by 48 plot takes a quarter of a second.

## Size the engine

The fifth tab asks bigger questions than the cheapest way to fly: which engine,
within what limit, in how many stages. They are asked of one short climb, the
[problems page](problems.md)'s worked example: from a circular orbit 638 km up
to one 2,040 km up in 28 minutes, by an electric engine whose jet power is
fixed. Fixed power is the key: thrust is twice the power over the exhaust
velocity, so a fast exhaust saves propellant but pushes gently, and a slow one
pushes hard but burns more. Somewhere between is the least propellant that
still arrives in time.

| Question | What the solver does | At the standard power |
| --- | --- | --- |
| Let the solver choose the exhaust velocity | Carries the exhaust velocity as one more state that never changes, free between two bounds, and minimizes the propellant at the end | 15.8 km/s, 135 kg of 1,000 (13.50%) |
| With a limit on engine-on time | Adds up the time the engine runs as a state, and limits its final value | Within 80% of the free answer's time: 14.0 km/s and 138.4 kg. The limit costs 3.4 kg |
| Only whole exhaust velocities | Branch and bound: solves with the value free, and if it falls between two allowed values, solves each side | 15.8 km/s is already whole. At the lower power the free answer is 8.4 km/s; 7.9 is kept and 15.8 cannot make the climb |
| A chemical burn, a coast, then an electric burn | Three phases joined end to end on one tank, solved together | 23.4% of the mass; the coast shrinks to its shortest and the electric engine runs for 26 of the 28 minutes |

Every answer is checked by flying it and against the conditions for a local
optimum, and gets a pass or fail. A limit that binds has a price: what one more
unit of it would save, from the Pontryagin report. Running the same question
with and without the limit, side by side, shows the price of the rule as
propellant. The three phases are drawn from the flight's own rows on one time
axis, and each phase has its own pass or fail beside the whole flight's. Whole
numbers say what they cost: at the lower power, 1.3 kg of propellant more than
the free choice, found after solving three problems. The pitfall is the powers: a climb of under half an hour needs about
15 kW per kilogram, far beyond any electric engine flown, because the example is
built to solve in seconds. The trades it shows are the real ones; the numbers
are a toy's. Each question takes 3 to 9 seconds.

### Start from learned answers

A solve spends most of its time getting from a rough first guess to the
neighbourhood of the answer. Across escapes that differ only in a few
numbers, here the thrust on each axis (0.9 to 1.5 mm/s²) and the keep-out
zone (54,000 to 64,000 km), the answers change smoothly with those numbers.
So answers already found can propose a start much closer than the usual
guess of a burn and a coast. The page ships forty such escapes, each solved,
flown and checked, and three ways to propose a start from them:

- the nearest example, the escape whose numbers are closest;
- an interpolant, which blends the examples by radial basis functions,
  $\hat x(p) = \sum_i w_i\, \phi(\lVert p - p_i \rVert)$, passing through
  every one;
- a small neural network fitted to them, where the optional extra is
  installed: `pip install "orbitect[learn]"`. Without it the page says so,
  and the other two work.

Nothing learned is trusted. *Find the escape from learned starts* takes a
thrust and keep-out zone, refines every proposal (and the usual guess, for
comparison) with the solver, and checks each by both reports; the table says
which converged, which fly and which are a local optimum, and how long each
took, and the cheapest that flies is the answer. Above it, a shipped table
gives the same twelve held-out escapes solved from each kind of start. The
saving is in the tail: a typical solve is a little faster, but the usual
guess sometimes lands where refinement has to work hard, and a learned start
does not. Pitfalls: a proposal is only as good as the examples around it, so
the numbers must stay inside the range they cover, which the page enforces;
the forty examples cost about ten minutes to solve, and pay for themselves
only over many solves of the same family; and with two numbers and forty
examples the nearest example does about as well as anything cleverer.
Reference: D. Izzo and E. Öztürk, "Real-time guidance for low-thrust
transfers using deep neural networks", *Journal of Guidance, Control, and
Dynamics* (2021), the one the engine's [learned starts page](learn.md) cites.

## Between orbits

The sixth tab is the transfer designer. Pick an orbit to leave and one to
reach, from the shipped orbits or a low orbit round the Moon, and it finds the
cheapest way across for each flight time, with what each costs in delta-v and
propellant and whether it checks out. The [transfers page](transfers.md) has
the methods; what a person sees is a trade.

**Direct routes.** A burn to leave, a coast, a burn to arrive: Lambert's
problem with three-body dynamics. For each flight time the designer scans
places to leave and places to arrive, keeps the cheapest coast, and refines it
into a local optimum in which where to leave and where to arrive are free too.
Each is flown and checked against the conditions for a local optimum. Shorter
flights cost more: from the southern L2 halo to the northern butterfly, about
480 m/s in two days and 380 in five.

Under the table, *Where to leave and where to arrive* shows the scan the direct
routes start from, one flight time at a time: a three-body porkchop, with each
place on the first orbit down the side and each on the second across, lighter
where the coast between them is cheaper. A blank cell is not ruled out, only not
found: Newton's method starts from a two-body guess about the Moon and misses
cells that guess is far from.

**Low-energy routes.** An unstable orbit has paths that leave it for nothing and
paths that arrive for nothing, its manifolds. Where they meet on a plane
through the Moon, the crossing costs little or nothing, and takes weeks. The
designer looks for them when the two orbits' marked points lie on either side
of the Moon and both orbits are unstable, and says why when it does not. Between the L1 and L2 Lyapunov
orbits of the same energy the crossing is free and takes 28 days; to a stable
orbit such as the butterfly nothing arrives for free.

**To a low lunar orbit.** A low orbit round the Moon is a destination of any
plane and any point: the vehicle must reach its height, moving across it at
circular speed. Each route leaves from a different place on the first orbit.
From the Gateway's 9:2 orbit to 100 km up, the best is about 670 m/s, nearly
all of it the second burn that turns a fast pass into a circle.

The chosen route is drawn in the 3D view between the two orbits, the orbit left
in teal and the one reached in pink. The pitfall is the model: everything here
is in the circular three-body problem with burns that act in an instant, and a
low-energy route has to survive the Sun, which the fidelity page shows it often
does not as found. A design takes a few minutes; fewer flight times are faster.

### Sizing the escape's engine

Below the four questions, *Size the engine for the escape* asks the same kind
of question of a real flight: the reference escape from the L2 halo with the
keep-out zone, for a 1,000 kg spacecraft whose engine has fixed jet power, so
a faster exhaust gives less thrust. The propellant as a function of the
exhaust velocity can have more than one valley on a flight in three-body
dynamics, so one free solve can settle in the wrong one. The engine makes the
choice in three steps, each an ordinary solve: a few fixed exhaust velocities;
then the exhaust velocity free in a bracket about the best of them, started
from its answer; then 3% either side of the choice. The choice passes when
both sides spend more and no fixed level spends less: the discrete form of the
condition for an optimal parameter, checked on flown answers rather than on
the solver's word.

The page draws every solve as propellant against exhaust velocity, rings the
choice, and lists each solve with what it is for. With 2,700, 3,300 and 4,000
m/s tried first: 3,193 m/s and 102.35 kg, confirmed, against 102.55 kg at the
best fixed level. The curve is flat near its least: 3% either side costs 0.13
and 0.16 kg. A level whose engine is too weak to make the flight in time is
shown as not converged, not dropped. About a minute; the demo ships the answer
for the default levels.

## Leave for good

The seventh tab plans a departure that is also a disposal: getting out of the
Earth-Moon system, and staying out. Pick an orbit and the mass, keep the 62,112
km zone or not, and the planner solves each engine's direct exit to 1.5
million km (instant burns, and one engine of 2 mm/s² carrying its mass), runs a
burn scan for the low-energy way out beside them, and coasts every ending on
for ten years with the real Sun at eight angles, every 45 degrees. A few
minutes.

Each way out gets a line: its delta-v, propellant and flight time, and how its
coasts ended, such as "stays away for ten years at all 8 Sun angles" or "comes
back at 2 of 8". Pressing it lists each Sun angle and draws the flight in the
3D view. From the reference halo with the zone, the direct exits stay away at
every angle; without the zone, the low-energy way out costs 0.5 m/s and comes
back within two months at two angles, 180 degrees apart, because the Sun's
tide repeats every half turn.

**The Sun-Earth gateway, as a measure.** Far from the Moon, the Sun and the
Earth-Moon pair are a three-body problem of their own, with a Jacobi constant
the Sun cannot change. Above its value at the Sun-Earth L1 and L2 points, about
1.5 million km out, the necks there are shut and a spacecraft outside the
Earth's region can never come back through them. Each Sun angle shows how far
the ending's constant sits from that value: shut by so much, or open by so
much. It is shown as a measure, not a pass or fail, because what a disposal
must meet is not settled yet; the coasts are the test. An open gateway means a
return is possible, not that it happens. The pitfall is a thin margin: the
Moon and the Earth's eccentric orbit move the constant by a few millionths.

## Keep station

Orbits like the Gateway's near-rectilinear halo are unstable: a small error
in where the spacecraft is grows by a large factor each revolution, and left
alone it leaves within about two months. *Keep station* flies the fix many
times over and says what it costs.

**The idea.** The orbit is symmetric about the x-z plane of the rotating
frame and crosses it at right angles, with no velocity along $x$. A drifting
spacecraft shows it first as a growing $v_x$ at those crossings. So once a
revolution, at apolune, a small burn is chosen to make $v_x = 0$ at a crossing
six and a half revolutions on, and nothing else:

$$
g(\Delta v) = v_x(t_c) = 0, \qquad
\Delta v_{k+1} = \Delta v_k - \frac{g}{|\nabla g|^2}\,\nabla g ,
$$

the smallest burn that meets the one condition, with the gradient from the
state transition matrix at the moving crossing. Each burn is computed from
the true state plus a navigation error and carried out with an execution
error; each trial draws its own. Most of the cost is not knowing exactly where
the spacecraft is, so the errors are the settings that matter. Pitfalls: one
trial is not a budget, so the page quotes the mean and the 95th percentile
over the trials; and the result is in the Earth-Moon model alone, where the
orbit is periodic. Reference: Guzzetti, Zimovan, Howell and Davis, AAS
17-395 (2017).

**What you choose.** The orbit (the Gateway's, or the reference L2 halo) and
the number of trials; under advanced settings the revolutions each trial
flies, how well the position and velocity are known, how far off each burn
is, and the spacecraft's mass and exhaust velocity.

**With the Sun.** The Sun pulls the orbit out of shape, so in a model with
the Sun the catalog orbit is no longer periodic, and keeping station on it
would mean fighting the Sun. *With the Sun* first carries the orbit into the
bicircular model with the Sun at the angle chosen: the orbit is laid down as
a chain of revolutions and made continuous in that model, with the Sun's mass
raised in stages. Each burn then aims for the carried orbit's own speed along
$x$ at the crossing downstream, not zero. The page says how far the carried
orbit moved from the original and its largest speed along $x$ at a far
crossing, and draws it beside the original. Pitfalls: the carried orbit
depends on where the Sun is at the start, so try more than one angle; and a
long chain wanders, so it is carried only twelve revolutions past those
flown. On the Gateway's orbit at 30 degrees the engine's runs move the orbit
by about 3,700 km, and keeping station costs about the same as without the
Sun, a metre per second a year.

**What you get.** PASS if every trial held the orbit for every revolution;
the delta-v a year and a revolution, mean and 95th percentile; the propellant
a year; and how many revolutions the same start lasts without burns. A chart
counts the trials by their delta-v a year, with the mean and 95th percentile
marked, and the view draws the orbit and the same start with the position
error and no burns, drifting away. *Add to the mission budget* turns the run
into a station-keeping leg for the years chosen, at the 95th percentile. Ten
trials of twelve revolutions take about four minutes, as a job.

## Mission budget

A mission is a list of legs, each with a delta-v. *Mission budget* turns them
into propellant, leg by leg, and checks them against what is on board.

**The idea.** Each leg starts with the mass the last one left, and the
rocket equation gives what it burns:

$$
m_{k+1} = m_k\, e^{-\Delta v_k / v_e}, \qquad m_{p,k} = m_k - m_{k+1} .
$$

The mass ratios multiply, so the total propellant does not depend on the
order of the legs, though each leg's share does. A margin multiplies a leg's
delta-v and is always shown. Pitfalls: station-keeping grows with the years
on station, so the leg's name says how many; and a delta-v from a solve that
already carried the mass gives the same propellant here, which is a check,
not a double count. Reference: Wertz, Everett and Puschell (eds.), *Space
Mission Engineering: The New SMAD* (2011), chapter 19.

**What you choose.** The spacecraft's mass, its exhaust velocity and,
optionally, the propellant on board; then the legs, each with a name, a
delta-v in m/s and a margin in percent. Legs can be typed, added from *Keep
station*, or added as an arrival at the Gateway's orbit: one burn at
perilune from a trans-lunar arrival at the speed given, a patched-conic
estimate (237.6 m/s at 0.9 km/s). *Fill in the Gateway mission* builds the
ready mission: that arrival, a year on station at the 95th percentile, and the
cheapest exit that stays gone for ten years at all eight Sun angles, each leg
with where its number came from and its own pass or fail.

**What you get.** Each leg's propellant in kg, and PASS if the propellant on
board covers the legs (or none was given) and no leg failed its own check,
with the totals in m/s and kg and what is left, in plain words. The budget is
recomputed as soon as anything changes: by the server live, and in the demo
by the page itself, which follows the same equation and is tested against
the engine's numbers.

For the Gateway mission at 1,000 kg and 3,000 m/s the arrival dominates by
two orders of magnitude: 237.6 m/s and 76.1 kg, against about a metre per
second a year to stay and half a metre per second to leave. A low-energy
arrival along the orbit's stable manifold costs far less and takes months; it
is not computed here, so the arrival is the leg to question first.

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

A family for the browser comes from the same module:

```python
from orbitect.apps.missions import browse_family

halos = browse_family("halo-l2-s")
for member, outside in zip(halos.members, halos.outside(62112.0)):
    print(
        f"{member.orbit.period_days:5.2f} days, {member.moon_closest_km:7.0f} km from the Moon, "
        f"{'stable' if member.stability.stable else 'unstable'}, "
        f"{'outside' if outside else 'inside'} the zone"
    )
```

`browse_family` puts the catalog's members in order along the family. The catalog
lists them by Jacobi constant, which turns around partway along many families, so
its order hops from one side of the turn to the other. Each member is then
measured with the engine: one period of its path, its stability from
`floquet`, and its closest pass of the Moon.

With `source="computed"` the family comes from `compute_family` and its branch
points from `find_bifurcations`, and `branch` follows a family that leaves it:

```python
followed = browse_family("halo-l2-s", source="computed")
for point in followed.branch_points:
    days = point.bifurcation.orbit.period_days
    print(f"{point.title} at {days:.2f} days: {point.branch_label or 'nothing leaves'}")

butterflies = browse_family("halo-l2-s", source="computed", branch=[2])
print(butterflies.label, butterflies.members[0].orbit.period_days)
```

An orbit's tubes come from `fly_tubes`, which takes any state on a periodic
orbit and its period:

```python
from collections import Counter

from orbitect.apps.missions import fly_tubes

orbit = halos.members[32].orbit
tubes = fly_tubes(orbit.x0, orbit.period_days, starts=8)
print("no zone:", Counter(tubes.outcomes()))
print("with it:", Counter(tubes.outcomes(62112.0)))
```

Its settings are `kind` (`"unstable"` for leaving, `"stable"` for arriving),
`days` (120; from 5 to 365), `starts` (24 points round the orbit, each on both
sides; from 4 to 60) and `time_limit_s`.

A trip's trade comes from `compare_routes`:

```python
from orbitect.apps.missions import Mission, compare_routes

trade = compare_routes(Mission(), kinds=["aimed"], flight_days=[120, 150])
for series in trade.series:
    zone = "with the zone" if series.zone else "without it"
    print(f"{series.label}, {zone}: {series.note}")
    for point in series.points:
        print(
            f"  {point.delta_v_ms:.4f} m/s, {1000 * point.propellant_kg:.1f} g, "
            f"{point.flight_days:.0f} days: {'pass' if point.passed else 'fail'}"
        )
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `mission` | the reference escape | Start orbit, destination, vehicle and the zone's radius |
| `kinds` | all five | Any of `direct`, `instant`, `scanned`, `shooting` (which starts from `scanned`), `aimed` |
| `zones` | both | `True` for answers with the zone, `False` for those without |
| `flight_days` | 60, 80, 100, 120, 150 | Limits on flight time for the two low-energy kinds; the longest is how long a coast may last |
| `time_limit_s` | none | Stop looking after this long; kinds not reached say so |

The settings of `browse_family`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `source` | `"catalog"` | `"computed"` follows the family from the model |
| `branch` | none | Branch points to leave by, in turn, each counted from 0 along its family |
| `max_members` | 60 | Most orbits of a computed family, from 5 to 200. Branch points are numbered along the family as followed with this setting |
| `points` | 181 | Samples along each orbit's path |
| `time_limit_s` | none | Give up after this long; the limit reaches into the engine's walk |

## The API

A solve takes from seconds to a minute and measuring a family a few seconds, so
each is a job: post it, then poll.

| Endpoint | Returns |
| --- | --- |
| `GET /api/health` | status and version |
| `GET /api/options` | start orbits, destinations, defaults, limits and the system's geometry |
| `GET /api/orbits/{name}` | one period of a start orbit, for drawing |
| `GET /api/families` | the families that can be browsed, with plain names |
| `GET /api/hill?jacobi_nd=C` | the forbidden region at a Jacobi constant, at once (about 0.05 s); `samples` (9 to 61, default 25) sets the mesh's grid |
| `GET /api/earth` | every way between two circular Earth orbits as an `orbitect.earth/1` document, at once (about 0.15 s). Query: `from_altitude_km` (400), `to_altitude_km` (35,786), `mass_kg` (1,000), `chemical_isp_s` (320), `electric_isp_s` (1,800) and `lead_deg` (0), the target's lead for the porkchop. A job of kind `earth` with the same request solves and checks every option, in about four minutes |
| `POST /api/jobs` | 202 and a job; the body gives a `kind` (`solve`, `family`, `manifold`, `trade`, `transfers` or `member`) and a `request`, and anything left out takes its default. A family's request is its `id`, and for one computed from the model `"source": "computed"`, with `branch` and `max_members` if wanted. A manifold's request is an orbit's `state_nd` and `period_days`, with `kind`, `days` and `starts` if wanted. A trade's request is a mission, as for a solve, with `flight_days`, `kinds` and `shooting_growth` (the most one shooting arc may multiply a change at its start, 10 to 1,000,000, default 1,000) if wanted; a point optimized by multiple shooting carries `arc_starts_days`, when each of its arcs starts, and every other point has it null; an aimed point carries `with_sun`, the same burn flown with the Sun at the trip's date (`passed`, `flight_days`, `verdict`), and every other point has it null. A transfers request is below. A member request names a computed `family` as a family job does, with `arclength_nd` (a place along it) or `period_days`, and returns an `orbitect.member/1` document whose `orbits` have the form of a family's members |
| `GET /api/jobs/{id}` | the job: `queued`, `running` with progress, `done` with a result, or `failed` with a reason |
| `POST /api/solves`, `GET /api/solves/{id}` | the same for a solve alone: the body is the mission itself |

Interactive documentation is at `/docs` while the server runs. That one page
loads its scripts from a public CDN, so it needs a connection; the viewer does not.

```sh
curl -X POST http://127.0.0.1:8000/api/solves \
  -H "Content-Type: application/json" \
  -d '{"start": "distant_retrograde", "destination": "leave_earth_moon"}'
```

```sh
curl -X POST http://127.0.0.1:8000/api/jobs \
  -H "Content-Type: application/json" \
  -d '{"kind": "family", "request": {"id": "halo-l2-s"}}'
```

Every kind of job shares one queue. One job runs at a time, for at most three
minutes (fifteen for a trade, which is several solves in a row), and reports
progress as it goes: a message, and for a family the share
of its orbits measured so far. Asking again for work that is queued, running or
done returns the same job, so a repeated request costs nothing. Errors come back as
`{"error": {"code": "...", "message": "..."}}` with a message fit to show a person.

### A solve

A finished solve carries an `orbitect.solve/1` document. Every key that holds a
physical quantity ends in its unit, and every block of states names its frame.
Positions are measured from the Earth-Moon barycenter. Besides what the example
shows, `propellant` gives what the flight burned, what was on board and what is
left, with a pass or fail and what the propellant follows (`thruster_effort`,
`delta_v` or `mass`), whether the solver kept to the tanks (`enforced`, true
whenever the mass is carried) and, with the mass carried, the
`effective_exhaust_velocity_ms` that would burn the same propellant at a fixed
exhaust velocity; for the electric engine `isp_range_s`, the lowest and highest
specific impulse it fired at, and `isp_in_band`, whether that stays within the
vehicle's `isp_min_s` and `isp_max_s`; `model` names the model it was flown in
(`cr3bp` or `sun`), with the Sun's angle at the marked start and, with the Sun,
its angle in degrees at each node time under `sun`; `dates` gives the UTC date
at the marked start and at departure, from which the time axis counts days;
`coasts` holds the ten-year coast after the engine is off, in the solved model
and in the other, each with `passed`, `verdict`, `return_days` and a drawn
`path` whose days continue the flight's; `stops` holds the coasts after an
early stop of the engine, each with its `day`, its `distance_km` and its two
`coasts` in the same form; `control.limit_type` is `per_axis` for thrusters and
`magnitude` for one engine or the electric engine; `jacobi_nd` gives the flight's energy at its `start` and
`end`; `moon_field`, when the request's `moon_field_degree` is not 0, holds the
answer solved again with the Moon's measured gravity: its `degree`,
`delta_v_ms`, `change_ms` from the point Moon, `lowest_altitude_km`, `passed`,
`verdict`, `same_route` (false when the solve settled on another route) and a
rotating-frame `path`, with the point Moon's `delta_v_ms` and
`lowest_altitude_km` under `point_moon`, or `found` false with a `note`;
`on_off`, when the request's `on_off` is true, holds the answer solved again
with the engine only on or off: `delta_v_ms`, `throttled_delta_v_ms`,
`change_ms`, `gap_pct` (over the throttled bound), `switches`, `burn_days`,
`phases`, `passed`, `verdict` and a rotating-frame `path` whose `engine_on`
says, node by node, whether the engine is on; and a
number that is infinite, such as an instant burn's thrust energy, is
`null`.

```json
{
  "schema": "orbitect.solve/1",
  "request": {
    "start": "halo_l2_southern",
    "destination": "leave_earth_moon",
    "vehicle": {"mass_kg": 1000.0, "thrust_n": 1.0, "exhaust_velocity_ms": 3000.0,
                "propellant_on_board_kg": 200.0, "power_w": 3000.0, "efficiency": 0.6,
                "isp_min_s": 1500.0, "isp_max_s": 3000.0},
    "options": {"keepout_km": 62112.0, "max_days": 120.0, "free_departure": false,
                "engine": "thrusters", "track_mass": false, "minimize": "propellant"}
  },
  "summary": {
    "delta_v_ms": 264.6,
    "propellant_kg": 106.2,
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

### A family

A finished family job carries an `orbitect.family/1` document, with the same
rules. Keys ending in `_nd` are in the engine's nondimensional units.

```json
{
  "schema": "orbitect.family/1",
  "id": "halo-l2-s",
  "label": "L2 halo orbits, southern",
  "description": "Three-dimensional loops around L2, ...",
  "group": "Around L2",
  "source": "catalog",
  "request": {"id": "halo-l2-s", "source": "catalog"},
  "summary": {
    "members": 41,
    "stable_members": 9,
    "period_days": {"min": 3.19, "max": 15.14},
    "arclength_nd": 2.791
  },
  "frame": "rotating",
  "members": [
    {
      "index": 0,
      "arclength_nd": 0.0,
      "period_days": 15.14,
      "jacobi_nd": 3.1521,
      "moon_closest_km": 51650.0,
      "stability": {
        "stable": false,
        "stability_index": 606.1,
        "growth_per_revolution": 1212.2,
        "tenfold_days": 4.91,
        "modes": [
          {"kind": "saddle", "label": "grows, staying on the same side of the orbit"},
          {"kind": "center", "label": "oscillates without growing"}
        ]
      },
      "state_nd": [1.1809, 0.0, -0.0001, 0.0, -0.1559, 0.0],
      "t_days": [0.0, 0.06275],
      "position_km": [[460200, 0, -40], [460194, -860, -40]]
    }
  ],
  "bifurcations": [],
  "scene": {
    "frame": "rotating",
    "moon": {"center_km": [384968.1, 0.0, 0.0], "radius_km": 1737.4}
  }
}
```

The members are in order along the family, and `arclength_nd` is what the slider
runs on. Each path covers one period, with points spaced evenly in distance, so a
fast pass of the Moon is as smooth as the slow far side; `t_days` gives the time
of each point. Positions are rounded to the km. A member stays outside a sphere
around the Moon exactly when its `moon_closest_km` is larger than the sphere's
radius, so a page can move a keep-out zone without asking again. A stable orbit's
`tenfold_days` is `null`.

A family computed from the model has `"source": "computed"`, a `request` that also
carries `branch` and `max_members`, and its branch points under `bifurcations`:

```json
{
  "index": 2,
  "kind": "period_doubling",
  "title": "Period doubling",
  "label": "a family with twice the period branches off",
  "arclength_nd": 2.1275,
  "period_days": 6.0919,
  "jacobi_nd": 3.058022,
  "new_family_period_days": 12.1838,
  "leaves": "Butterfly orbits, southern",
  "request": {"id": "halo-l2-s", "source": "computed", "branch": [2], "max_members": 60},
  "state_nd": [1.0118, 0.0, -0.1739, 0.0, -0.0799, 0.0],
  "t_days": [0.0, 0.1235],
  "position_km": [[394313, 0, -67775], [394297, -867, -67692]]
}
```

`kind` is `fold`, `branch` or `period_doubling`, and `title` says it in plain
words. `leaves` names what leaves the family there and `request` is what to post
to get it; both are `null` at a fold, where nothing leaves. The orbit's own path
is given like a member's. A family reached this way has a `parent` block with the
parent's `request`, the index of the `bifurcation` it left by and that point's
`arclength_nd` on the parent; for a family asked for by name `parent` is `null`.

### An orbit's tubes

A finished manifold job carries an `orbitect.manifold/1` document:

```json
{
  "schema": "orbitect.manifold/1",
  "request": {"state_nd": [1.0182, 0.0, -0.1793, 0.0, -0.0947, 0.0], "period_days": 6.472,
              "kind": "unstable", "days": 120.0, "starts": 24, "name": "L2 halo orbits, southern, orbit 33"},
  "kind": "unstable",
  "days": 120.0,
  "escape_km": 1500000.0,
  "frame": "rotating",
  "orbit": {"name": "...", "period_days": 6.472, "jacobi_nd": 3.0505, "growth_per_revolution": 1.892,
            "frame": "rotating", "t_days": [0.0, 0.11277], "position_km": [[396780, 0, -69871], [396765, -938, -69805]]},
  "outcomes": [
    {"id": "reached", "label": "Leaves the Earth-Moon system", "count": 7},
    {"id": "timeout", "label": "Still nearby after 120 days", "count": 39},
    {"id": "keepout", "label": "Enters the keep-out zone", "count": 0},
    {"id": "Moon surface", "label": "Hits the Moon", "count": 2}
  ],
  "trajectories": [
    {"phase_days": 0.0, "side": 1, "outcome": "timeout", "flight_days": 120.0,
     "moon_closest_km": 2567.5, "t_days": [30.9687, 31.9188], "position_km": [[393377, 10966, -59456], [395429, 4036, -68771]]}
  ],
  "push": {
    "frame": "rotating",
    "best": {"phase_days": 3.236, "moon_distance_km": 2709.1, "direction": [-0.004, -0.9997, -0.025]},
    "rows": [{"phase_days": 0.0, "position_km": [396780, 0, -69871], "velocity_kms": [0.0, -0.0963, 0.0],
              "gain": 0.352, "direction": [0.936, 0.347, -0.057]}]
  },
  "scene": {"frame": "rotating", "moon": {"center_km": [384968.1, 0.0, 0.0], "radius_km": 1737.4}}
}
```

The numbers are shortened and rounded here. No keep-out zone is applied. A
trajectory enters a zone exactly when its `moon_closest_km` is not larger than
the zone's radius, and its ending is then `keepout`, which `outcomes` names with
a count of zero; that is how the page shows both columns from one document. Each
trajectory starts beside the orbit at `phase_days` of the lap, on `side` 1 or -1;
its `t_days` count from that start and run from 0 down for a stable tube. The
path is for drawing: it is filled in between the integrator's steps with a curve
that matches the model's position, velocity and acceleration, good to about
10 km, and it begins where the trajectory is first 1,000 km off the orbit.
`push.rows` go round the orbit: `gain` is how much of the orbit's growing motion
a small burn there starts, as a fraction of the best place, and `direction` is
the unit vector to burn along, or against.

### Free transfers

A `transfers` job's request is an orbit's `state_nd` and `period_days`, its
`family`, and if wanted `days` (each leg's longest flight, 30; from 5 to 60) and
`samples` (points round each orbit its tube is cut from, 60; from 12 to 120).
About half a minute. The result is an `orbitect.transfers/1` document:

| Key | Meaning |
| --- | --- |
| `jacobi_nd` | The Jacobi constant both orbits share |
| `departure`, `arrival` | Each orbit's family, `label`, `period_days`, `state_nd` and `position_km` |
| `section` | The plane: its `label`, `x_km`, whether the tubes are cut `below` the Moon, and its two `axes` |
| `cuts` | `leaving` and `arriving`: each crossing as `[y_km, vy_ms]` |
| `transfers` | Free ones first: `free`, `passed`, `flight_days`, `days_to_section`, `delta_v_ms` and `position_gap_km` at the section, `moon_closest_km`, `miss_km` (flown in one piece, how far it ends from the arrival leg), `section_point`, `checks`, and the path as `t_days` and `position_km` |

### A Hill region

`GET /api/hill` returns an `orbitect.hill/1` document:

| Key | Meaning |
| --- | --- |
| `jacobi_nd` | The Jacobi constant |
| `exact` | False in a demo, where one region stands for each range between two gateways |
| `gateways_nd` | The value at which each of `L1` to `L5` opens |
| `open` | Which are open at this constant |
| `labels` | The same in plain words, from the way between the Earth and the Moon outward |
| `frame` | `rotating`: the region exists only in the frame that turns with the Moon |
| `surface` | The zero-velocity surface as a mesh: `vertices_km`, whole km, and `triangles`, triples of indices into them |
| `curves_km` | Its edge in the plane of the Moon's orbit, as closed lines |

At the default 25 samples the surface has about 9,500 vertices and 19,000
triangles, about 580 kB of JSON. A family's members now also carry `closure_km`,
how far each ends from where it began after one period, and the family
`closure_limit_km`, the limit of the check.

### Between Earth orbits

An `orbitect.earth/1` document holds the `request`, the `body` with its
`radius_km`, `r1_km` and `r2_km`, and the trade's `summary` (`least_delta_v`,
`least_delta_v_ms`, `fastest`, `fastest_days`, `least_propellant`,
`least_propellant_kg`, `solved`, `all_checks_passed`, `complete`). `options`
lists each way with `name`, `engine`, `delta_v_ms`, `flight_days`,
`propellant_kg`, the `solved_` values, `agreement`, `flyable`, `optimal` and a
`note`; a value not computed is null. `paths` draws each option in the orbits'
plane, Earth-centered and inertial (`frame`, `center`), as `position_km` with
its `revolutions`. `porkchop` gives `departure_days`, `flight_days`, a grid of
`delta_v_ms` by departure then flight time (null where no transfer), the
`best` cell and `complete`.

### A trade

A finished trade job carries an `orbitect.trade/1` document:

```json
{
  "schema": "orbitect.trade/1",
  "request": {
    "start": "halo_l2_southern",
    "destination": "leave_earth_moon",
    "vehicle": {"mass_kg": 1000.0, "thrust_n": 1.0, "exhaust_velocity_ms": 3000.0},
    "options": {"keepout_km": 62112.0, "max_days": 120.0, "free_departure": false},
    "flight_days": [60.0, 80.0, 100.0, 120.0, 150.0],
    "kinds": ["direct", "instant", "scanned", "aimed"]
  },
  "start": {"id": "halo_l2_southern", "label": "L2 halo orbit", "period_days": 6.4328},
  "destination": {"id": "leave_earth_moon", "label": "Leave the Earth-Moon system"},
  "zone": {"label": "Keep-out zone", "radius_km": 62112.0},
  "series": [
    {
      "kind": "direct",
      "zone": true,
      "label": "Direct, thrusting",
      "description": "Leave at once under the spacecraft's own thrust, ...",
      "note": "",
      "elapsed_s": 8.1,
      "points": [
        {
          "flight_days": 42.5,
          "delta_v_ms": 264.6,
          "propellant_kg": 106.2,
          "passed": true,
          "verdict": "The trajectory can be flown and is a local optimum",
          "detail": "Thrusting at up to 1 N on each axis, then coasting",
          "limit_days": null
        }
      ]
    },
    {
      "kind": "aimed",
      "zone": true,
      "label": "A small burn, aimed",
      "description": "...",
      "note": "0 of 60 trajectories that leave the orbit arrive, so there is no burn to aim.",
      "elapsed_s": 1.6,
      "points": []
    }
  ],
  "cheapest": {
    "with_zone": {"kind": "instant", "flight_days": 37.5, "delta_v_ms": 163.6, "propellant_kg": 53.1, "passed": true, "verdict": "...", "detail": "...", "limit_days": null},
    "without_zone": {"kind": "aimed", "flight_days": 149.8, "delta_v_ms": 0.00068, "propellant_kg": 0.00023, "passed": true, "verdict": "...", "detail": "...", "limit_days": 150.0}
  }
}
```

There are two series for each kind asked for, with the zone and without, in that
order. A series with no answer has an empty `points` and its reason in `note`; a
series with answers may carry a caution there. `limit_days` is the flight time
that was allowed when a low-energy point was looked for. `cheapest` is the least
delta-v among the points that passed, with the zone and without. A trade that
runs out of time is still a document: the kinds it did not reach say so.

`GET /api/families` returns the menu as an `orbitect.families/1` document: each
family's `id`, `label`, `description`, `group`, number of `members` and range of
`period_days`, and the `default` family to open on.

## The demo

```sh
python -m orbitect.apps.web.demo site
```

writes the viewer into `site` as plain files, with every start orbit and
destination solved once by the real engine using the default spacecraft, and
every family of orbits measured once. Any file
server can host the folder. The documentation build does this on every change to
the main branch and publishes the result beside these pages, so the demo always
shows what the current engine computes.

A few answers take minutes each: the Earth trip solved and checked, the twelve
climb questions and the two designed transfers. Those are computed once and
shipped with the package in `orbitect/apps/web/precomputed`, and the demo copies
them, so the documentation build stays fast. A test checks that each still has
the form of a document built today. After a change to the engine or to their
documents, refresh them with

```sh
python -m orbitect.apps.web.demo site --refresh-precomputed
```

which solves them afresh (about twenty minutes) and rewrites the shipped files.

In the demo the flight's advanced settings are shown but locked, because answers
exist only for the defaults. A mission the engine cannot solve keeps its
plain-language reason. The orbit browser works in full, keep-out radius included,
because that check is made in the page. `--start NAME` limits the export to chosen
start orbits and `--family ID` to chosen families, `--time-limit` sets how long
one solve or one family may take (300 seconds by default) and `--jobs N` runs N
at once.

The 42 families add 2.4 MB of files to the site, 0.9 MB as a web server sends
them compressed, and about half a minute to the export. The page fetches a family
only when it is chosen: 50 kB for a typical one, 244 kB for the largest.

Four families computed from the model are in the demo as well: the southern L2
halos with the butterflies that leave them, and the L2 Lyapunov orbits with the
halos that leave them. They add 1.4 MB (0.5 MB compressed) and about a minute and
a half. `--computed KEY` chooses others, where a key is a family id followed by
the branch points taken, such as `halo-l2-s.2`; `--computed none` leaves them
out. A family or branch that is not in the demo says so.

The demo also carries the tubes of two southern L2 halos from the catalog, the
first orbit and the 6.5-day near-rectilinear one (orbits 1 and 33), leaving and
arriving: four files, 1.3 MB (0.5 MB compressed) and about a minute. `--tubes`
chooses others by family and member, such as `halo-l2-s.m32`. For any other
orbit the demo says its tubes are not included.

It carries the free transfers from orbit 9 of the L1 Lyapunov orbits computed
from the model, one file of 21 kB (8 kB compressed), with the family itself
(another 322 kB, 119 kB compressed), and about half a minute of the export. `--transfers FAMILY` chooses others, with
`.computed` for a family computed from the model, and `--transfers none` leaves
them out.

It carries the forbidden region at five energies, one inside each range between
two gateways, at 21 samples: five files, 2.0 MB (0.7 MB compressed) and under a
second of the export. The page shows the one for the range the energy falls in
and says so.

It carries the default mission made robust against the default spread, one
file of 351 kB (154 kB compressed), shipped precomputed: it takes five minutes.
Another spread says it is not in the demo.

It carries the comparison of kinds of start and one escape found from
learned starts (1.2 mm/s², a 60,000 km keep-out zone), two files of 11 kB in
all. The forty examples themselves, 177 kB, ship with the package for the
live server and stay out of the demo, which has nothing to solve.

It carries the default mission solved again with the Moon's measured gravity
to degree 4, one file of 259 kB (119 kB compressed), shipped precomputed so the
export does not spend the minute it takes. Other degrees say they are not in
the demo.

It carries station-keeping on the Gateway's orbit with the default settings
and the Gateway mission built on it, two files of 177 kB (68 kB compressed), shipped
precomputed: the run takes minutes. Other settings say they are not in the
demo; the budget's legs can still be edited there, since the rocket equation
needs no solver. The same station-keeping run with the Sun at 30 degrees is a
third file of 89 kB (38 kB compressed), shipped too: it takes ten minutes.

And it carries the trade for the reference trip, one file of 6 kB that takes
about eight minutes of the export to make. `--trade ORBIT` chooses other start
orbits, `--trade none` leaves it out, and `--trade-kind` limits the kinds of
answer looked for.

## What the viewer covers

Everything the engine can do, the viewer should be able to show. This table has
one row for each call in the engine's "For the front end" sections
([families](families.md), [guide](guide.md), [problems](problems.md), [earth](earth.md), [transfers](transfers.md), [benchmarks](benchmarks.md), [search](search.md)). A row says where the viewer shows
the call, which stage will, or why it stays out. A test fails when a call has no
row. Engine sessions add a row with the stage; the front end fills in the view.

| Engine call | In the viewer |
| --- | --- |
| `collect` | Shown. Size the engine: *Start from learned answers*, forty escapes solved and checked ahead of time and shipped, so a new one starts close to its answer |
| `Dataset.load` | Stays out. Stored examples read back; the viewer uses what was fitted to them |
| `nearest_start` | Stays out. A starting trajectory for the solver, with nothing of its own to show |
| `Interpolant` | Stays out. A starting trajectory for the solver |
| `NeuralWarmStart.fit` | Stays out. A starting trajectory for the solver; fitted ahead of time |
| `solve_from_proposal` | Stays out. The solve behind a learned start |
| `compare_starts` | Shown. Size the engine: the shipped table of the same twelve escapes solved from each kind of start, with the time saved |
| `find_trajectory` | Shown. Size the engine: *Find the escape from learned starts*, each proposal refined and checked, the best with its two reports |
| `list_families` | Shown. Browse orbits: the family menu |
| `sample_family` | Shown. Browse orbits: a family from JPL's catalog, in order along the family |
| `floquet` | Shown. Browse orbits: each orbit's color, and its stability in plain words |
| `compute_family` | Shown. Browse orbits: *The model*, for the 23 families the atlas builds |
| `continue_family` | Shown. Browse orbits: it is what follows a computed family and each family that branches off |
| `family.closest_approach_km` | Shown. Browse orbits: closest pass of the Moon, measured orbit by orbit with the same call the family uses |
| `family.outside` | Shown. Browse orbits: the keep-out check on every orbit, and the count for the family |
| `find_bifurcations` | Shown. Browse orbits: branch points on the bar and in the panel |
| `branch_family` | Shown. Browse orbits: *Show this family* |
| `family.member` | Shown. Browse orbits: letting go of the slider between two orbits of a computed family finds the orbit there |
| `family.at` | Shown. Browse orbits: *Go to the orbit with a period of*, for a computed family |
| `floquet_frame` | Shown. Browse orbits: arrows round the chosen orbit, and where a small burn does most in a sentence |
| `manifold` | Shown. Browse orbits: *Show where this orbit leads*, leaving and arriving, counted with the keep-out zone and without |
| `crossings` | Shown. Browse orbits: *Find free transfers*, the Poincaré section through the Moon |
| `cut_manifold` | Shown. Browse orbits: *Find free transfers*, each tube's crossings of the section |
| `find_connections` | Shown. Browse orbits: *Find free transfers*, a ring on the section and a path in the 3D view |
| `gateways` | Shown. Browse orbits: *Where it can never go*, the marks on the energy slider |
| `open_gateways` | Shown. Browse orbits: *Where it can never go*, each gateway open or shut in plain words |
| `speed` | Stays out. The surface and its edge say everything a person needs; a map of speeds adds nothing they act on |
| `zero_velocity_curve` | Shown. Browse orbits: *Where it can never go*, the edge in the plane of the Moon's orbit |
| `zero_velocity_surface` | Shown. Browse orbits: *Where it can never go*, the faint shell, opening and closing with the energy slider |
| `solve` | Shown. Plan a flight: *Find trajectory* |
| `feasibility_report` | Shown. Plan a flight: *Can it be flown?* |
| `pontryagin_report` | Shown. Plan a flight: *Is it a local optimum?* and what each limit costs |
| `solution.summary` | Shown. Plan a flight: the headline numbers and every measure of the flight |
| `solution.rows` | Shown. Plan a flight: the thrust history on the timeline; the path drawn is the flown one |
| `report.rows` | Shown. Plan a flight: the checks behind each report |
| `feasibility.summary` | Shown. Plan a flight: the pass or fail badge |
| `optimality.summary` | Shown. Plan a flight: the pass or fail badge |
| `optimality.price_rows` | Shown. Plan a flight: *What each limit costs* |
| `max_seconds` | Shown. Every job has a time limit, and it reaches into the engine's own |
| `progress` | Shown. The progress line and bar under a running job |
| `global_search` | Shown. Plan a flight: *Look for a cheaper route*, the distinct answers cheapest first with how often each was found, and the low-energy baseline beside them; a job of up to half an hour |
| `search_result.rows` | Shown. Plan a flight: *Every solve*, one row a solve with its pass or fail |
| `search_result.basin_rows` | Shown. Plan a flight: the distinct answers, cheapest first, each drawn on request |
| `search_result.summary` | Shown. Plan a flight: the verdict in a sentence, with how many solves converged and flew |
| `low_energy_baseline` | Shown. Plan a flight: one line under every answer with the Earth and the Moon alone: the smallest burn that gets there by coasting, or that none does |
| `burn_seeds` | Stays out. Starting trajectories for the search, with nothing of their own to show |
| `hop_guess` | Stays out. A disturbed copy of an answer, for the search's own use |
| `scan_burns` | Shown. Compare routes: *A small burn, then a long coast* |
| `scan.refine` | Shown. Compare routes: it is what shrinks each scanned burn |
| `scan.trade` | Shown. Compare routes: the smallest burn for each limit on flight time |
| `scan.rows` | Shown. Compare routes: each point's delta-v, flight time and burn |
| `map_departures` | Shown. Compare routes: *A small burn, aimed* |
| `solve_indirect` | Shown. Plan a flight: *Check the answer again by the indirect method*, under advanced settings |
| `solve_robust` | Shown. Plan a flight: *Make it robust*, the spread as four settings, the plan beside the one as solved and the price in a sentence; the first stage only |
| `robust_result.summary` | Shown. Plan a flight: the two plans' delta-v and days, the price, and how many test cases each survives |
| `robust_result.rows` | Shown. Plan a flight: *Each test case*, one row a case with a pass or fail for each plan |
| `certify` | Shown. Plan a flight: both plans flown in the test cases; *Draw* shows the robust plan's flights faintly round it |
| `fly_case` | Shown. Plan a flight: each faint flight on the drawing is one case flown |
| `flow_expansion` | Stays out. State transition tensors, a building block for how a spread of starts flows; the viewer shows robust plans through `solve_robust` and `certify` |
| `robust_problem` | Stays out. The stacked problem behind the robust solve, for solving another way |
| `tightened` | Stays out. A problem with limits drawn in, a step of the robust solve |
| `solve_shooting` | Shown. Compare routes: *A small burn, optimized*, the scanned burn refined to a local optimum |
| `shooting_mesh` | Shown. Compare routes: under *Advanced settings*, how finely the flight is cut, and the arcs of the optimized small burn as a strip |
| `shooting.summary` | Shown. Compare routes: the optimized burn's numbers, arcs and first-order measure |
| `BCR4BP.from_system` | Shown. Plan a flight: *Model*, with the Sun, placed by the date at the marked start |
| `model.sun_position` | Stays out. The Sun is a hundred times farther than the scene reaches, so its direction, from `model.sun_angle`, is drawn instead |
| `model.sun_angle` | Shown. Plan a flight: a ray toward the Sun that turns as the flight plays |
| `escape_problem` | Shown. Plan a flight: every choice, and the model switch, pose the escape through it |
| `coast_on` | Shown. Plan a flight: *After the engine is off*, ten years on in the model it was solved in and in the other, each with a pass or fail; the first drawn on after the flight |
| `coast_from` | Shown. Plan a flight: *If the engine stopped early*, four stops past the L2 point's distance, each coasted ten years in both models with a pass or fail, the chosen one drawn |
| `DepartureMap.fly` | Shown. Compare routes: each aimed burn flown again with the Sun at the trip's date, with a pass or fail and the same orbit with no burn as the baseline |
| `coast.summary` | Shown. Plan a flight: each coast's verdict, return day, closest and farthest distance in the solve document |
| `coast.rows` | Shown. Plan a flight: the coast's path, drawn out to 3 million km |
| `smooth_step` | Stays out. A building block for models, with nothing of its own to draw |
| `smooth_sign` | Stays out. A building block for models |
| `smooth_abs` | Stays out. A building block for models |
| `smooth_max` | Stays out. A building block for models |
| `smooth_min` | Stays out. A building block for models |
| `clip` | Stays out. A building block for models |
| `Table1D` | Stays out. A building block for models |
| `Table2D` | Stays out. A building block for models |
| `Epoch.from_utc` | Shown. Plan a flight: *Date at the marked start* |
| `epoch.utc` | Shown. Plan a flight: the date on the timeline as the flight plays |
| `epoch.iso` | Shown. Every document carries its dates in ISO form, UTC; the timeline shows the calendar date |
| `epoch.jd` | Stays out. A Julian date is for scripts; a person reads the calendar date the timeline shows |
| `epoch.seconds` | Stays out. Seconds past J2000 are for scripts; a person reads the calendar date |
| `mean_sun_phase_deg` | Shown. Plan a flight: the date places the Sun |
| `synodic_frame` | Shown. Plan a flight: *In the full ephemeris*, the frame that places the answer on its date and turns the dated coast back into the rotating view |
| `frame.to_inertial` | Shown. Plan a flight: *In the full ephemeris*, the answer's last state placed on its date |
| `frame.to_rotating` | Shown. Plan a flight: *In the full ephemeris*, the dated coast drawn in the rotating view, date by date |
| `EphemerisModel.from_spice` | Shown. Plan a flight: *In the full ephemeris*, a third coast with a pass or fail when the optional extra is installed, and a plain note when it is not. The model switch to solve in it waits for the engine to pose the escape there |
| `Perturbed` | Shown. Plan a flight: *The Moon's gravity* poses the solve in a perturbed model, the measured field added to the CR3BP |
| `sunlight.sunlight` | Shown. Plan a flight: a line under every answer on time in shadow, and the coast drawn darker where it is |
| `propagate_regularized` | Stays out. How the integrator steps through a close pass; the flights it flies are drawn like any other |
| `stack_revolutions` | Shown. Browse orbits: *In the real solar system*, the orbit laid down as six revolutions of nodes |
| `carry_into` | Shown. Browse orbits: *In the real solar system*, the chain placed on its dates in DE440, with the optional extra |
| `refine_trajectory` | Shown. Browse orbits: *In the real solar system*, the carried orbit drawn beside the original, with its pass or fail and how far it moved |
| `refine_in_stages` | Shown. Browse orbits: *In the real solar system*, grown a stretch at a time in DE440 |
| `continue_through` | Shown. Browse orbits: *In the real solar system*, with the Sun's mass raised in two steps |
| `cross_check_gmat` | Stays out. GMAT is an optional engine, not installed with the viewer; the solver's own two reports are its checks |
| `lunar_field` | Shown. Plan a flight: *The Moon's lumps*, to degree 20 through `lunar_gravity` |
| `read_shadr` | Stays out. A field from the user's own file; the viewer uses the shipped GRAIL field |
| `fetch_field` | Stays out. A setup step; the shipped field covers every degree the viewer uses |
| `fetch_lunar_kernels` | Stays out. A setup step; the viewer turns the Moon by the IAU model, offline |
| `lunar_axes` | Stays out. The Moon's wobble of a few degrees does not show at the viewer's scale |
| `locked_axes` | Stays out. As `lunar_axes` |
| `lunar_gravity` | Shown. Plan a flight: *The Moon's lumps*, the start orbit flown 30 days with the field and as a point, for starts within 10,000 km of the Moon |
| `IauLunarAxes` | Shown. Plan a flight: *The Moon's lumps* turn the field with the Moon by this model, offline |
| `Extended(model, constants, totals, clock)` | Shown. Size the engine: the exhaust velocity as a constant the solver chooses, and engine-on time as a total |
| `state_limit(model, name)` | Shown. Size the engine: *With a limit on engine-on time*, beside the free answer |
| `auto_scaling(problem, guess)` | Stays out. A solver setting with a safe default; its sizes are shown under advanced settings only if asked for |
| `solve_phases(phases, guesses)` | Shown. Size the engine: *A chemical burn, a coast, then an electric burn*, each phase drawn in turn with its length |
| `solve_phases_on_mesh(phases, guesses)` | Stays out. The fixed-mesh form of `solve_phases`, for tests and warm starts |
| `phased_feasibility_report(solution)` | Shown. Size the engine: the phased flight's pass or fail, flown as one flight |
| `phased_pontryagin_report(solution)` | Shown. Size the engine: the phased flight's local-optimum pass or fail |
| `solve_whole(problem, guess)` | Shown. Size the engine: *Only whole exhaust velocities* |
| `solve_switching(problem, guess)` | Shown. Plan a flight: *The engine cannot throttle*, the on-or-off answer beside the throttled one and what switching costs, with its own pass or fail; live only |
| `switching_phases(solution)` | Stays out. The rounding step of `solve_switching` on its own, for tests and custom solves |
| `sum_up_rounding(shares, durations)` | Stays out. The rounding rule inside `solve_switching` |
| `switched.summary` | Shown. Plan a flight: the cost over the throttled bound, in percent, and the number of switches |
| `switched.rows` | Shown. Plan a flight: *Draw* on the on-or-off line, the switched flight amber where the engine is on |
| `phased.summary` | Shown. Size the engine: the phased flight's propellant and each phase's length |
| `phased.rows` | Shown. Size the engine: every phase's nodes on one time axis, drawn amber where the engine pushes |
| `phased_report.summary` | Shown. Size the engine: each phase's own pass or fail beside the whole flight's |
| `whole.summary` | Shown. Size the engine: the whole value kept and what rounding cost, in kg |
| `whole.rows` | Shown. Size the engine: the branches tried, in sentences |
| `carry_problem(problem, model, seed)` | Shown. Plan a flight: *Solve it again in the real solar system*, beside the answer without it, with its own pass or fail |
| `outside_body(model, body, radius_km)` | Shown. Plan a flight: the keep-out zone and the Earth's floor of the real-system solve, moving with their bodies |
| `beyond_barycenter(model, radius_km)` | Shown. Plan a flight: the real-system solve's end, the same distance from the moving center of mass |
| `departure_sweep(problem, seed, dates, build)` | Shown. Plan a flight: *When to leave*, delta-v against departure date in the real solar system, the cheapest ringed and gaps where a date did not converge; shipped precomputed, and a job for the flight on the form |
| `to_rotating_guess(solution, model)` | Stays out. Used by the sweep to seed each date from its neighbour; nothing of its own to show |
| `sweep.summary` | Shown. Plan a flight: *When to leave*, the cheapest and dearest dates and the spread, in words |
| `sweep.rows` | Shown. Plan a flight: *When to leave*, one point per date on the chart, a cross where none converged |
| `rotating_lunar_gravity(degree)` | Shown. Plan a flight: *The Moon's gravity*, a point or the measured field to degree 4, 8 or 16; the answer solved again with it, beside the point Moon, with its own pass or fail, the closest pass and a plain note when the solve took another route |
| `size_constant(problem, constant, levels, seed)` | Shown. Size the engine: *Size the engine for the escape*, every solve as propellant against exhaust velocity, the choice ringed and its check |
| `escape_sizing_problem` | Shown. Size the engine: the escape it sizes |
| `escape_sizing_seed` | Stays out. Used by the sizing to start each level; nothing of its own to show |
| `trade.summary` | Shown. Size the engine: the choice, its propellant and the pass or fail |
| `trade.rows` | Shown. Size the engine: every solve on the chart and in the table |
| `sun_earth_jacobi(model, t, x)` | Shown. Leave for good: each ending's Sun-Earth constant, as its margin to the gateway |
| `sun_earth_gateway(model)` | Shown. Leave for good: the gateway each margin is measured from |
| `judge_disposal(t, x)` | Shown. Leave for good: each ending coasted ten years at eight Sun angles, listed one per angle; the gateway as a measure, no badge |
| `plan_departure()` | Shown. Leave for good: every way out from the chosen orbit, its cost and how its coasts ended, drawn in 3D |
| `least_thrust(problem, guess)` | Shown. Plan a flight: where the electric engine finds no trajectory, the least thrust this escape needs beside the engine's own, in newtons, with what lowers it |
| `least_thrust_problem(problem)` | Stays out. The problem behind `least_thrust`, for custom solves |
| `least.summary` | Shown. Plan a flight: the least thrust, whether the engine has it, and how long it runs flat out, in the message and under it |
| `least.rows` | Shown. Plan a flight: *Draw the least-thrust flight*, amber where the engine is flat out |
| `verdict.summary` | Shown. Leave for good: how many Sun angles came back, in the line for each way out |
| `verdict.rows` | Shown. Leave for good: one line per Sun angle |
| `departure.summary` | Shown. Leave for good: in the document; the lines say the cheapest themselves |
| `departure.rows` | Shown. Leave for good: one line per way out |
| `station_keeping(orbit)` | Shown. Keep station: pick an orbit and the errors; the delta-v a revolution and a year over the trials as a chart and in words, with the uncontrolled orbit drawn drifting away |
| `crossing_sensitivity(model, t0, x0, count, span)` | Shown. Keep station: inside every burn of the run; nothing of its own to draw |
| `target_burn(model, t0, x0, count, span)` | Shown. Keep station: each burn of the run; their sum per trial is the chart |
| `carry_reference(orbit, model, revolutions)` | Shown. Keep station: *With the Sun*, the orbit carried into the model drawn beside the original, and how far it moved |
| `carried.summary` | Shown. Keep station: how far the Sun moves the orbit and its largest speed along x at a far crossing, in words |
| `mission_budget(legs)` | Shown. Mission budget: legs as rows, propellant per leg, the totals and a pass or fail against the propellant on board |
| `station_keeping_leg(result, years)` | Shown. Keep station: *Add to the mission budget*, the delta-v a year at the 95th percentile times the years |
| `Leg(name, delta_v_ms)` | Shown. Mission budget: one editable row, with its margin and where its number came from |
| `perilune_insertion_leg(orbit, v_infinity_kms)` | Shown. Mission budget: *Add an arrival at the Gateway's orbit*, from the arrival speed |
| `disposal_leg(orbit)` | Shown. Mission budget: the Gateway mission's disposal row, with its own pass or fail and the coasts in its note |
| `nrho_mission()` | Shown. Mission budget: *Fill in the Gateway mission*, arrive, stay and leave; shipped precomputed |
| `keeping.summary` | Shown. Keep station: the pass badge and the headline numbers |
| `keeping.rows` | Shown. Keep station: one bar count per trial on the chart |
| `budget.summary` | Shown. Mission budget: the totals, what is left and the pass badge |
| `budget.rows` | Shown. Mission budget: the propellant column, one row per leg |
| `scaling.summary` | Stays out. The sizes a solver setting worked out for itself |
| `circular_transfer_trade(r1_km, r2_km)` | Shown. Earth orbits: the options table, its headline, and *Solve and check each option* as a job |
| `hohmann(r1, r2, mu)` | Shown. Earth orbits: the Hohmann row, its ellipse drawn, and the porkchop's time scale |
| `bi_elliptic(r1, r2, rb, mu)` | Shown. Earth orbits: the bi-elliptic row and both half ellipses drawn, the far point at twice the second orbit's radius |
| `edelbaum(r1, r2, mu, acceleration)` | Shown. Earth orbits: a spiral row for each of three thrust levels |
| `edelbaum_profile(r1, r2, mu, acceleration)` | Shown. Earth orbits: each spiral drawn from its radius history, with how many times it goes round |
| `solve_hohmann(ratio, units)` | Shown. Earth orbits: through *Solve and check each option* |
| `solve_spiral(ratio, thrust, units)` | Shown. Earth orbits: through *Solve and check each option*, for spirals of up to 45 revolutions |
| `fly_burns(transfer, units)` | Shown. Earth orbits: the bi-elliptic row's pass or fail after *Solve and check each option* |
| `qlaw(model, x0, thrust)` | Shown. Earth orbits: *A quick preview*, the Q-law at 10 mm/s² with its delta-v, time and propellant, drawn on request |
| `porkchop(start, target, mu, departures, flight_times)` | Shown. Earth orbits: *Meeting a target*, a 48 by 48 heat map with the cheapest cell ringed |
| `trade.rows` | Shown. Earth orbits: the options table |
| `trade.summary` | Shown. Earth orbits: the headline, least delta-v, least propellant and fastest |
| `transfer.summary` | Shown. Earth orbits: each closed-form transfer's burns, in the line under the table |
| `flight.summary` | Shown. Earth orbits: the preview's numbers |
| `chart.rows` | Shown. Earth orbits: the porkchop's cells |
| `chart.summary` | Shown. Earth orbits: the cheapest cell, ringed and in words |
| `design_transfer(departure, arrival)` | Shown. Between orbits: every route for each flight time, direct and low-energy, with propellant and checks, the chosen one drawn |
| `scan_two_burn(model, departure, arrival, flight_times)` | Shown. Between orbits: *Where to leave and where to arrive*, one heat map per flight time |
| `two_burn_arc(model, start, end_position, flight_time, velocity)` | Stays out. One cell of the scan; the scan is what is shown |
| `refine_two_burn(model, departure, arrival, seed)` | Shown. Between orbits: each direct route is refined through the designer |
| `transfer_problem(model, departure, arrival, seed)` | Stays out. The problem behind `refine_two_burn`, for custom solves; the designer's engine rows show its results |
| `manifold_seeds(model, departure, arrival)` | Shown. Between orbits: the low-energy rows, through the designer |
| `descent_seeds(model, departure, target)` | Shown. Between orbits: the routes to a low lunar orbit, one from each place, through the designer |
| `optimize_descent(model, departure, target, seed)` | Shown. Between orbits: each descent optimized through the designer |
| `orbit_tables(model, orbit)` | Stays out. An orbit in the form a solve reads it; nothing to show |
| `CircularOrbit(radius_km)` | Shown. Between orbits: *Low lunar orbit* as a destination, its height under advanced settings |
| `orbit_trade.rows` | Shown. Between orbits: the routes table |
| `orbit_trade.summary` | Shown. Between orbits: the headline, the cheapest direct and low-energy routes |
| `two_burn_scan.rows` | Shown. Between orbits: the coasts behind the heat map, in the document |
| `accuracy_report` | Planned, F8. Plan a flight: *How accurate is it?*, the error along the trajectory with each switch marked, and the refinement passes |
| `RefinementLog` | Planned, F8. Plan a flight: the refinement passes as they finish, for a progress view |
| `run_benchmark` | Planned, F8. The benchmark board: one problem solved live, with its row and both reports |
| `run_all` | Planned, F8. The benchmark board, filling in row by row as each problem is solved |
| `benchmark_run.rows` | Planned, F8. The board's table: published value, ours, the gap, both reports, mesh and time |
| `benchmark_run.summary` | Planned, F8. The board's headline: how many problems pass |
| `load_board` | Planned, F8. The benchmark board as published, shown without solving |

## How it is built

- `orbitect.apps.missions` is the adapter between a person's choices and the
  engine. It turns a start, a destination and a vehicle into a problem, solves it
  and checks it, and it orders and measures a family of orbits. It needs nothing
  from the web.
- `orbitect.apps.documents` writes the JSON.
- `orbitect.apps.web` is a FastAPI app with a one-at-a-time job queue for every
  kind of long computation, and the page itself: plain HTML, CSS and JavaScript
  modules with no build step.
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
- The trade compares leaving an orbit, for the thruster-per-axis vehicle. Other
  engines (one steerable engine, a mass carried in the model, constant power), a
  choice of what to minimize, and the low-energy answers optimized by multiple
  shooting are in the engine and not yet on the chart. The low-energy kinds need
  an unstable start orbit, and a start inside the zone cannot be compared at all,
  since the trip with the zone cannot be posed.
- From the catalog the orbit browser shows the shipped members, 8 to 41 a family,
  so the slider moves in steps. Their order along the family is worked out from
  the members themselves, which is reliable where they are close together and
  less so across a wide gap.
- Nineteen of the 42 families cannot be computed from the model yet and are shown
  from the catalog only. Of those that can, some are slow or do not start: the L3
  Lyapunov family takes about two and a half minutes, and the 1:2 resonant family
  fails to find its first orbit. The viewer reports either in plain words.
- A branch point is followed to one side only: north of the plane from a branch
  point, and the side the butterflies are on from a period doubling.
- An orbit's tubes are flown from the orbit as given. In the demo they exist for
  two orbits only; live, for any orbit of any family. With the stars held still
  they are drawn for the flight as it would be seen from outside. Poincaré
  sections of a tube and free transfers between two orbits are next.
- A computed family ends at the first orbit that dips below the lunar surface and
  keeps that orbit, so its last member fails the surface check.
