"""Export the viewer as a static site with precomputed results.

A live solve needs a server with a CPU to spare. A demo does not: every start
orbit and destination is solved once, here, with the real engine and the default
vehicle, every family of orbits is measured once, and the answers are written as
files beside the viewer. The page then
runs anywhere that serves files, such as GitHub Pages.

The output folder holds the viewer's own files and a ``demo`` folder::

    index.html, css/, js/, vendor/
    demo/manifest.json                 which solves exist, or why one does not
    demo/options.json                  an orbitect.options/1 document
    demo/orbits/<start>.json           an orbitect.orbit/1 document per start
    demo/solves/<start>--<destination>.json   an orbitect.solve/1 document each
    demo/families.json                 an orbitect.families/1 document
    demo/families/<family>.json        an orbitect.family/1 document per family
    demo/computed/<key>.json           the same for a family computed from the model
    demo/tubes/<key>.json              an orbitect.manifold/1 document per orbit and kind
    demo/trades/<start>--<destination>.json   an orbitect.trade/1 document per trip
    demo/transfers/<key>.json          an orbitect.transfers/1 document per orbit
    demo/hill/<regime>.json            an orbitect.hill/1 document for each range of
                                       energy between two gateways

``index.html`` gains one line that tells the page to read these files instead of
calling the solve API. A mission that cannot be posed or solved is recorded in
the manifest with its plain-language reason, and the page shows that reason.

Run it with ``python -m orbitect.apps.web.demo DIR``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from orbitect import __version__
from orbitect.apps.documents import (
    carried_document,
    disposal_document,
    earth_document,
    families_document,
    family_document,
    gateway_document,
    hill_document,
    keeping_document,
    learned_document,
    manifold_document,
    mission_document,
    options_document,
    orbit_document,
    orbit_transfer_document,
    problem_document,
    sizing_document,
    solve_document,
    start_comparison_document,
    sweep_document,
    trade_document,
    transfers_document,
    transfers_request_document,
)
from orbitect.apps.hill import hill_region, regime_jacobis
from orbitect.apps.missions import (
    CLIMB_POWERS,
    DEFAULT_DEPARTURE_UTC,
    DEFAULT_FAMILY,
    DESTINATIONS,
    EARTH_ORBITS,
    QUESTIONS,
    ROUTE_KINDS,
    TUBE_KINDS,
    Climb,
    EarthTrip,
    Mission,
    MissionError,
    OrbitPair,
    RouteTrade,
    Tubes,
    browse_family,
    carry_orbit,
    compare_routes,
    design_orbit_transfer,
    earth_trade,
    family_infos,
    find_from_learned,
    fly,
    fly_tubes,
    gateway_mission,
    keep_station,
    plan_disposal,
    size_escape_engine,
    solve_climb,
    sweep_departures,
)
from orbitect.apps.transfers import PARTNERS, FreeTransfers, find_free_transfers
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.jobs import Browser, Solver
from orbitect.orbits.catalog import list_orbits

__all__ = [
    "DEMO_COMPUTED",
    "DEMO_SCHEMA",
    "DEMO_TRADES",
    "DEMO_TUBES",
    "MODE_TAG",
    "computed_key",
    "export_demo",
    "main",
    "solve_key",
    "tubes_key",
]

DEMO_SCHEMA = "orbitect.demo/1"

MODE_TAG = '<meta name="orbitect-mode" content="demo" />'
"""The line added to ``index.html`` that switches the page to precomputed results."""

_VIEWPORT = '<meta name="viewport"'


DEMO_COMPUTED = ("halo-l2-s", "halo-l2-s.2", "lyapunov-l2", "lyapunov-l2.0", "lyapunov-l1")
"""The computed families a demo carries unless told otherwise.

Two families followed from the model with their branch points, and one family
that leaves each: the butterflies off the southern L2 halos, and the northern
halos off the L2 Lyapunov orbits. And the L1 Lyapunov orbits, whose free
transfers across the Moon the demo carries.
"""


DEMO_TUBES = ("halo-l2-s.m0", "halo-l2-s.m32")
"""The orbits whose tubes a demo carries unless told otherwise, each leaving and arriving.

Two members of the southern L2 halos as the catalog has them: the one beside the
Lyapunov orbits, and a near-rectilinear halo orbit of 6.5 days.
"""


DEMO_TRADES = ("halo_l2_southern",)

DEMO_EARTH_SOLVED = ("leo--geo",)

PRECOMPUTED_DIR = Path(__file__).parent / "precomputed"
"""Answers that take minutes, computed once and shipped: the solved Earth trip, the
climb questions and the designed transfers. The demo copies them instead of solving
again; ``--refresh-precomputed`` solves them afresh and rewrites them here."""

DEMO_DESIGNS = ("halo_l2_southern--butterfly_northern", "nrho_9_2_l2_southern--low_lunar")
"""Transfers between orbits the demo designs, with the default vehicle and flight times."""
"""Earth trips whose every option the demo solves and checks: a few minutes each."""
"""The start orbits whose trips a demo compares route by route unless told otherwise."""


def _trade_one(
    task: tuple[Callable[..., RouteTrade], str, str, tuple[str, ...], float],
) -> _Outcome:
    """Compare the routes of one trip; return the document or the error, and a log line."""
    comparer, start, destination, kinds, time_limit_s = task
    began = time.monotonic()
    document: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    try:
        trade = comparer(
            Mission(start=start, destination=destination), kinds=kinds, time_limit_s=time_limit_s
        )
    except MissionError as failure:
        error = {"code": failure.code, "message": failure.message}
        outcome = f"none ({failure.code})"
    else:
        document = trade_document(trade)
        outcome = f"{sum(len(series.points) for series in trade.series)} answers"
    seconds = time.monotonic() - began
    return document, error, f"trade {start} -> {destination}: {outcome} ({seconds:.0f} s)"


DEMO_TRANSFERS = ("lyapunov-l1.computed",)
"""Families whose transfers across the Moon a demo carries unless told otherwise: a
family id for the catalog's members, with ``.computed`` for those of the model."""

DEMO_TRANSFER_JACOBI = 3.15
"""The energy of the demo's transfers: below the L2 gateway, so the way across is open."""

DEMO_HILL_SAMPLES = 21
"""Samples a side of the demo's Hill regions: about 400 kB each."""


def tubes_key(family_id: str, member: int, kind: str) -> str:
    """Return the manifest key of an orbit's tubes: its family, its place in it, the kind."""
    return f"{family_id}.m{member}.{kind}"


def _parse_tubes(key: str) -> tuple[str, int]:
    """Split ``"halo-l2-s.m32"`` into a catalog family's id and a member's index."""
    family_id, _, member = key.partition(".m")
    if family_id not in family_infos() or not member.isdigit():
        raise KeyError(
            f"unknown orbit {key!r} for tubes; give a family id and a member counted "
            "from 0, such as 'halo-l2-s.m32'"
        )
    return family_id, int(member)


def solve_key(start: str, destination: str) -> str:
    """Return the manifest key of a precomputed solve."""
    return f"{start}|{destination}"


def computed_key(family_id: str, branch: Sequence[int] = ()) -> str:
    """Return the manifest key of a computed family: its id, then each branch point taken."""
    return ".".join([family_id, *(str(index) for index in branch)])


def _parse_computed(key: str) -> tuple[str, tuple[int, ...]]:
    """Split a computed family's key into its id and the branch points taken."""
    family_id, *taken = key.split(".")
    if family_id not in family_infos() or not all(index.isdigit() for index in taken):
        raise KeyError(
            f"unknown computed family {key!r}; give a family id, then a branch point "
            "number for each family left, such as 'halo-l2-s.2'"
        )
    return family_id, tuple(int(index) for index in taken)


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON: a NaN or an infinity would not load in a browser.
    path.write_text(json.dumps(document, allow_nan=False, separators=(",", ":")))


_DEFAULT_MISSION = Mission()

LEARN_SHOWN = (1.2, 60000.0)
"""Thrust (mm/s^2) and keep-out radius (km) of the escape the demo finds from learned starts."""

KEEPING_SUN_SHOWN = 30.0
"""The Sun's angle, degrees, of the station-keeping run the demo ships with the Sun."""

MOON_FIELD_SHOWN = 4
"""Degree of the Moon's measured gravity the demo's default mission is solved again with."""

_Outcome = tuple[dict[str, Any] | None, dict[str, str] | None, str]


def _solve_one(task: tuple[Solver, str, str, float]) -> _Outcome:
    """Solve one mission; return its document or its error, and a line for the log.

    A plain function of plain arguments, so it can run in another process.
    """
    solver, start, destination, time_limit_s = task
    began = time.monotonic()
    document: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    try:
        result = solver(Mission(start=start, destination=destination), time_limit_s=time_limit_s)
    except MissionError as failure:
        error = {"code": failure.code, "message": failure.message}
        outcome = f"none ({failure.code})"
    else:
        document = solve_document(result)
        outcome = f"{result.delta_v_ms:.1f} m/s, {'pass' if result.passed else 'FAIL'}"
    seconds = time.monotonic() - began
    return document, error, f"{start} -> {destination}: {outcome} ({seconds:.0f} s)"


def _family_one(task: tuple[Browser, str, tuple[int, ...] | None, float]) -> _Outcome:
    """Measure one family; return its document or its error, and a line for the log.

    ``branch`` is None for a catalog family and the branch points taken, possibly
    none, for a computed one.
    """
    browser, family_id, branch, time_limit_s = task
    began = time.monotonic()
    document: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    name = f"family {family_id}"
    try:
        if branch is None:
            ribbon = browser(family_id, time_limit_s=time_limit_s)
        else:
            name = f"computed {computed_key(family_id, branch)}"
            ribbon = browser(
                family_id, source="computed", branch=branch, time_limit_s=time_limit_s
            )
    except MissionError as failure:
        error = {"code": failure.code, "message": failure.message}
        outcome = f"none ({failure.code})"
    else:
        document = family_document(ribbon)
        outcome = f"{len(ribbon)} orbits"
    seconds = time.monotonic() - began
    return document, error, f"{name}: {outcome} ({seconds:.0f} s)"


def _tubes_one(
    task: tuple[Callable[..., Tubes], str, list[float], float, str, str, float],
) -> _Outcome:
    """Fly one orbit's tubes; return their document or their error, and a line for the log."""
    flier, key, state, period_days, kind, name, time_limit_s = task
    began = time.monotonic()
    document: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    try:
        tubes = flier(state, period_days, kind=kind, name=name, time_limit_s=time_limit_s)
    except MissionError as failure:
        error = {"code": failure.code, "message": failure.message}
        outcome = f"none ({failure.code})"
    else:
        document = manifold_document(tubes)
        outcome = f"{len(tubes.manifold)} trajectories"
    seconds = time.monotonic() - began
    return document, error, f"tubes {key}: {outcome} ({seconds:.0f} s)"


@contextmanager
def _workers(jobs: int) -> Iterator[Callable[..., Iterable[_Outcome]]]:
    """Yield a ``map``: the built-in one, or one that spreads work over processes."""
    if jobs == 1:
        yield map
        return
    # Fresh interpreters, not forks: the solver's native libraries are not fork-safe.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        yield pool.map


def export_demo(
    out_dir: Path,
    *,
    starts: Sequence[str] | None = None,
    families: Sequence[str] | None = None,
    computed: Sequence[str] | None = None,
    tubes: Sequence[str] | None = None,
    transfers: Sequence[str] | None = None,
    trades: Sequence[str] | None = None,
    trade_kinds: Sequence[str] = ROUTE_KINDS,
    solver: Solver = fly,
    browser: Browser = browse_family,
    flier: Callable[..., Tubes] = fly_tubes,
    finder: Callable[..., FreeTransfers] = find_free_transfers,
    comparer: Callable[..., RouteTrade] = compare_routes,
    time_limit_s: float = 300.0,
    jobs: int = 1,
    earth_solved: Sequence[str] = (),
    climbs: bool = False,
    designs: Sequence[str] = (),
    precomputed: Path = PRECOMPUTED_DIR,
    refresh: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Write the viewer and precomputed results for every start and destination.

    Parameters
    ----------
    out_dir : Path
        Folder to write. Its ``demo`` subfolder and the viewer's files are
        replaced; anything else in it is left alone.
    starts : sequence of str, optional
        Start orbits to solve from. Defaults to every shipped orbit. The page
        still lists all of them and says which are not in the demo.
    families : sequence of str, optional
        Orbit families to include, by id. Defaults to every family. The page
        still lists all of them and says which are not in the demo.
    computed : sequence of str, optional
        Families to compute from the model as well, each by its key: a family
        id, then a branch point number for each family left, joined by dots.
        ``"halo-l2-s.2"`` is the family leaving the southern L2 halos at their
        third branch point. Defaults to :data:`DEMO_COMPUTED`.
    tubes : sequence of str, optional
        Orbits whose tubes to fly, leaving and arriving: each a catalog family's
        id and a member counted from 0 along it, such as ``"halo-l2-s.m32"``.
        The family must be among ``families``. Defaults to :data:`DEMO_TUBES`,
        less any whose family is left out.
    trades : sequence of str, optional
        Start orbits whose trip to the first destination is compared route by
        route. Defaults to :data:`DEMO_TRADES`, less any not among ``starts``.
    trade_kinds : sequence of str
        The kinds of answer a trade looks for. All of them by default.
    solver : Solver
        What solves a mission. Defaults to the real engine.
    browser : Browser
        What measures a family of orbits. Defaults to the real engine.
    flier : callable
        What flies an orbit's tubes. Defaults to the real engine.
    comparer : callable
        What compares the routes of a trip. Defaults to the real engine. A trade
        may take five times ``time_limit_s``.
    time_limit_s : float
        Longest one solve or one family may take, in seconds.
    jobs : int
        Solves or families to run at once, each in its own process. With more
        than one, the solver and the browser must be importable by name, as the
        defaults are.
    log : callable
        Receives one line per solve and per family, in the order they are listed.

    Returns
    -------
    dict
        The manifest, an ``orbitect.demo/1`` document, as written.

    Raises
    ------
    KeyError
        If a name in ``starts`` is not a shipped orbit, one in ``families`` is
        not a family, or one in ``computed`` or ``tubes`` cannot be read.
    ValueError
        If ``jobs`` is less than one.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    known = list(list_orbits())
    chosen = known if starts is None else list(starts)
    for name in chosen:
        if name not in known:
            raise KeyError(f"unknown orbit {name!r}; choose from {sorted(known)}")

    known_families = list(family_infos())
    chosen_families = known_families if families is None else list(families)
    for name in chosen_families:
        if name not in known_families:
            raise KeyError(f"unknown family {name!r}; choose from {sorted(known_families)}")

    chosen_computed = [
        _parse_computed(key) for key in (DEMO_COMPUTED if computed is None else computed)
    ]

    chosen_trades = [name for name in DEMO_TRADES if name in chosen] if trades is None else trades
    for name in chosen_trades:
        if name not in known:
            raise KeyError(f"unknown orbit {name!r} for a trade; choose from {sorted(known)}")

    chosen_tubes = [_parse_tubes(key) for key in (DEMO_TUBES if tubes is None else tubes)]
    if tubes is None:
        chosen_tubes = [(name, member) for name, member in chosen_tubes if name in chosen_families]
    for name, _ in chosen_tubes:
        if name not in chosen_families:
            raise KeyError(f"tubes need the family {name!r} to be in the demo as well")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(STATIC_DIR, out_dir, dirs_exist_ok=True)
    page = out_dir / "index.html"
    html = page.read_text()
    if MODE_TAG not in html:
        if _VIEWPORT not in html:
            raise RuntimeError("index.html has no viewport line to add the demo switch after")
        html = html.replace(_VIEWPORT, f"{MODE_TAG}\n    {_VIEWPORT}", 1)
        page.write_text(html)

    demo = out_dir / "demo"
    if demo.exists():
        shutil.rmtree(demo)
    _write(demo / "options.json", options_document())
    for name in known:
        _write(demo / "orbits" / f"{name}.json", orbit_document(name))

    tasks = [
        (solver, start, destination, time_limit_s)
        for start in chosen
        for destination in DESTINATIONS
    ]
    solves: dict[str, dict[str, Any]] = {}
    with _workers(jobs) as run:
        for (_, start, destination, _), (document, error, line) in zip(
            tasks, run(_solve_one, tasks), strict=True
        ):
            key = solve_key(start, destination)
            if document is None:
                solves[key] = {"error": error}
            else:
                file = f"solves/{start}--{destination}.json"
                _write(demo / file, document)
                solves[key] = {"file": file}
            log(line)

    _write(demo / "families.json", families_document())
    family_tasks: list[tuple[Browser, str, tuple[int, ...] | None, float]] = [
        *((browser, name, None, time_limit_s) for name in chosen_families),
        *((browser, name, branch, time_limit_s) for name, branch in chosen_computed),
    ]
    ribbons: dict[str, dict[str, Any]] = {}
    followed: dict[str, dict[str, Any]] = {}
    with _workers(jobs) as run:
        for (_, name, branch, _), (document, error, line) in zip(
            family_tasks, run(_family_one, family_tasks), strict=True
        ):
            listed, key, folder = ribbons, name, "families"
            if branch is not None:
                listed, key, folder = followed, computed_key(name, branch), "computed"
            if document is None:
                listed[key] = {"error": error}
            else:
                file = f"{folder}/{key}.json"
                _write(demo / file, document)
                listed[key] = {"file": file}
            log(line)

    # Tubes start from the orbits as the family documents have them.
    tube_tasks = []
    flown: dict[str, dict[str, Any]] = {}
    for name, member in chosen_tubes:
        for kind in TUBE_KINDS:
            key = tubes_key(name, member, kind)
            flown[key] = {}  # keeps the manifest in the order asked
            entry = ribbons.get(name, {})
            if "file" not in entry:
                flown[key] = {"error": entry.get("error")}
                continue
            family = json.loads((demo / entry["file"]).read_text())
            if member >= len(family["members"]):
                raise KeyError(f"the family {name!r} has no member {member} for tubes")
            orbit = family["members"][member]
            label = f"{family['label']}, orbit {member + 1}"
            tube_tasks.append(
                (flier, key, orbit["state_nd"], orbit["period_days"], kind, label, time_limit_s)
            )
    with _workers(jobs) as run:
        for task, (document, error, line) in zip(
            tube_tasks, run(_tubes_one, tube_tasks), strict=True
        ):
            key = task[1]
            if document is None:
                flown[key] = {"error": error}
            else:
                file = f"tubes/{key}.json"
                _write(demo / file, document)
                flown[key] = {"file": file}
            log(line)

    destination = next(iter(DESTINATIONS))
    trade_tasks = [
        (comparer, start, destination, tuple(trade_kinds), 5.0 * time_limit_s)
        for start in chosen_trades
    ]
    compared: dict[str, dict[str, Any]] = {}
    with _workers(jobs) as run:
        for (_, start, _, _, _), (document, error, line) in zip(
            trade_tasks, run(_trade_one, trade_tasks), strict=True
        ):
            key = solve_key(start, destination)
            if document is None:
                compared[key] = {"error": error}
            else:
                file = f"trades/{start}--{destination}.json"
                _write(demo / file, document)
                compared[key] = {"file": file}
            log(line)

    # Free transfers across the Moon, from the orbit of each chosen family whose
    # energy is nearest the one the families page uses: one search each.
    crossed: dict[str, dict[str, Any]] = {}
    wanted_transfers = list(DEMO_TRANSFERS if transfers is None else transfers)
    if transfers is None:
        wanted_transfers = [
            name
            for name in wanted_transfers
            if (followed if name.endswith(".computed") else ribbons)
            .get(name.removesuffix(".computed"), {})
            .get("file")
        ]
    for wanted in wanted_transfers:
        name = wanted.removesuffix(".computed")
        source = "computed" if wanted != name else "catalog"
        if name not in PARTNERS:
            raise KeyError(f"the family {name!r} has no partner across the Moon")
        entry = (followed if source == "computed" else ribbons).get(name, {})
        if "file" not in entry:
            raise KeyError(f"transfers need the family {wanted!r} to be in the demo as well")
        members = json.loads((demo / entry["file"]).read_text())["members"]
        member = min(
            range(len(members)),
            key=lambda k: abs(members[k]["jacobi_nd"] - DEMO_TRANSFER_JACOBI),
        )
        chosen = members[member]
        key = f"{name}.computed.m{member}" if source == "computed" else f"{name}.m{member}"
        began = time.monotonic()
        try:
            found = finder(
                chosen["state_nd"], chosen["period_days"], name, time_limit_s=time_limit_s
            )
        except MissionError as failure:
            crossed[key] = {
                "family": name,
                "source": source,
                "member": member,
                "error": {"code": failure.code, "message": failure.message},
            }
            log(f"transfers {key}: {failure.message}")
            continue
        request = transfers_request_document(
            chosen["state_nd"], chosen["period_days"], name, member=member, source=source
        )
        file = f"transfers/{key}.json"
        _write(demo / file, transfers_document(found, request))
        crossed[key] = {"file": file, "family": name, "source": source, "member": member}
        log(f"transfers {key}: {len(found.transfers)} ({time.monotonic() - began:.0f} s)")

    # The Hill region changes shape only where a gateway opens, so one region for
    # each range between two gateways shows every shape for a fifth of the bytes
    # of a fine slider. The page snaps to the range an energy falls in.
    regions: dict[str, Any] = {}
    for regime, jacobi in regime_jacobis().items():
        region = hill_region(jacobi, samples=DEMO_HILL_SAMPLES)
        file = f"hill/{regime}.json"
        _write(demo / file, hill_document(region, exact=False))
        regions[regime] = {"file": file, "jacobi_nd": jacobi}
    log(f"hill regions: {len(regions)}")

    def shipped(file: str, compute: Callable[..., dict[str, Any]], label: str) -> None:
        """Copy a shipped answer into the demo, or compute it (and ship it, if refreshing)."""
        stored = precomputed / file
        if stored.exists() and not refresh:
            (demo / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stored, demo / file)
            log(f"{label} (shipped)")
            return
        began = time.monotonic()
        document = compute()
        _write(demo / file, document)
        if refresh:
            _write(stored, document)
        log(f"{label} ({time.monotonic() - began:.0f} s)")

    # Between Earth orbits: the closed forms of every pair of named orbits, which
    # take a fraction of a second, and the solved and checked trade for a few.
    earth: dict[str, Any] = {}
    for low, high in combinations(EARTH_ORBITS, 2):
        key = f"{low}--{high}"
        trip = EarthTrip(
            from_altitude_km=EARTH_ORBITS[low][1], to_altitude_km=EARTH_ORBITS[high][1]
        )
        file = f"earth/{key}.json"
        _write(demo / file, earth_document(earth_trade(trip)))
        earth[key] = {"file": file}
        if key in earth_solved:
            earth[key]["solved"] = f"earth/{key}.solved.json"
            shipped(
                earth[key]["solved"],
                lambda trip=trip: earth_document(
                    earth_trade(trip, solve_options=True, max_seconds=time_limit_s)
                ),
                f"earth {key}: solved",
            )
    log(f"earth trips: {len(earth)}")

    # The problems page: every question at every engine power, the defaults otherwise.
    problems: dict[str, Any] = {}
    if climbs:
        for question in QUESTIONS:
            for power, (_, value) in CLIMB_POWERS.items():
                key = f"{question}--{power}"
                file = f"problems/{key}.json"
                try:
                    shipped(
                        file,
                        lambda question=question, value=value: problem_document(
                            solve_climb(Climb(question, value))
                        ),
                        f"problem {key}",
                    )
                except MissionError as error:
                    problems[key] = {"error": {"code": error.code, "message": str(error)}}
                    continue
                problems[key] = {"file": file}
    log(f"problems: {len(problems)}")

    # The transfer designer: a few pairs of orbits, minutes each.
    designed: dict[str, Any] = {}
    for key in designs:
        departure, arrival = key.split("--")
        file = f"designs/{key}.json"
        try:
            pair = OrbitPair(departure=departure, arrival=arrival)
            shipped(
                file,
                lambda pair=pair: orbit_transfer_document(
                    design_orbit_transfer(pair, max_seconds=4.0 * time_limit_s)
                ),
                f"design {key}",
            )
        except MissionError as error:
            designed[key] = {"error": {"code": error.code, "message": str(error)}}
            continue
        designed[key] = {"file": file}
    log(f"designs: {len(designed)}")

    # When to leave: the one-engine escape over a month of dates, about an hour,
    # so copied from the shipped file and only recomputed when refreshing.
    sweeps: dict[str, Any] = {}
    sweep_file = "sweeps/escape--single.json"
    if refresh or (precomputed / sweep_file).exists():
        shipped(sweep_file, lambda: sweep_document(sweep_departures()), "sweep escape--single")
        sweeps["escape--single"] = {"file": sweep_file}
    log(f"sweeps: {len(sweeps)}")

    # Sizing the escape's engine: about a minute, so shipped like the others.
    sizings: dict[str, Any] = {}
    if climbs:
        shipped(
            "sizing/escape.json",
            lambda: sizing_document(size_escape_engine()),
            "sizing escape",
        )
        sizings["escape"] = {"file": "sizing/escape.json"}
    log(f"sizings: {len(sizings)}")

    # Leaving for good: the plan from the reference halo, a few minutes, shipped.
    disposals: dict[str, Any] = {}
    if climbs:
        shipped(
            "disposal/halo_l2_southern.json",
            lambda: disposal_document(plan_disposal()),
            "disposal halo_l2_southern",
        )
        disposals["halo_l2_southern"] = {"file": "disposal/halo_l2_southern.json"}
    log(f"disposals: {len(disposals)}")

    # The default mission solved again with the Moon's measured gravity, shipped.
    moon_field: dict[str, Any] = {}
    if climbs:
        lumpy = Mission(moon_field_degree=MOON_FIELD_SHOWN)
        shipped(
            "solves/moon-field.json",
            lambda: solve_document(fly(lumpy)),
            f"moon field degree {MOON_FIELD_SHOWN}",
        )
        moon_field = {
            "start": lumpy.start,
            "destination": lumpy.destination,
            "degree": MOON_FIELD_SHOWN,
            "file": "solves/moon-field.json",
        }

    # Station-keeping on the Gateway's orbit and the mission budgeted on it:
    # minutes each, so shipped.
    keeping: dict[str, Any] = {}
    gateway: dict[str, Any] = {}
    if climbs:
        shipped(
            "budget/gateway.json",
            lambda: gateway_document(gateway_mission()),
            "gateway mission",
        )
        shipped(
            "keeping/nrho_9_2_l2_southern.json",
            lambda: json.loads((demo / "budget/gateway.json").read_text())["keeping"],
            "keeping nrho_9_2_l2_southern",
        )
        plan = json.loads((demo / "budget/gateway.json").read_text())
        keeping["nrho_9_2_l2_southern"] = {
            "file": "keeping/nrho_9_2_l2_southern.json",
            "request": {"orbit": "nrho_9_2_l2_southern", **plan["keeping"]["settings"]},
        }
        # The same with the Sun at 30 degrees, the orbit carried into that model first.
        shipped(
            "keeping/nrho_9_2_l2_southern--sun30.json",
            lambda: keeping_document(keep_station(sun_phase_deg=KEEPING_SUN_SHOWN)),
            f"keeping nrho_9_2_l2_southern with the Sun at {KEEPING_SUN_SHOWN:g} degrees",
        )
        sunny = json.loads((demo / "keeping/nrho_9_2_l2_southern--sun30.json").read_text())
        keeping["nrho_9_2_l2_southern|sun"] = {
            "file": "keeping/nrho_9_2_l2_southern--sun30.json",
            "request": {"orbit": "nrho_9_2_l2_southern", **sunny["settings"]},
        }
        gateway = {
            "file": "budget/gateway.json",
            "request": plan["settings"],
            "insertion": {
                "orbit": "nrho_9_2_l2_southern",
                "v_infinity_kms": plan["settings"]["v_infinity_kms"],
                "leg": plan["legs"][0],
            },
        }

    # The route search for the default mission: half an hour, so shipped only.
    search: dict[str, Any] = {}
    if climbs and (precomputed / "search" / "default.json").exists():
        shipped("search/default.json", lambda: {}, "route search default")
        search = {
            "start": _DEFAULT_MISSION.start,
            "destination": _DEFAULT_MISSION.destination,
            "file": "search/default.json",
        }

    # The default mission made robust against the default spread: minutes, shipped.
    robust: dict[str, Any] = {}
    if climbs:
        sturdy = Mission(robust=True)
        shipped("solves/robust.json", lambda: solve_document(fly(sturdy)), "robust default")
        robust = {
            "start": sturdy.start,
            "destination": sturdy.destination,
            "options": mission_document(sturdy)["options"],
            "file": "solves/robust.json",
        }

    # Learned warm starts: the comparison of kinds of start, and one escape found
    # from learned starts, both shipped.
    learn: dict[str, Any] = {}
    if climbs and (precomputed / "learn" / "comparison.json").exists():
        (demo / "learn").mkdir(parents=True, exist_ok=True)
        _write(
            demo / "learn" / "comparison.json",
            start_comparison_document(
                json.loads((precomputed / "learn" / "comparison.json").read_text())
            )
            | {"network_available": False},
        )
        shipped(
            "learn/found.json",
            lambda: learned_document(
                find_from_learned(*LEARN_SHOWN, precomputed / "learn" / "escape.npz")
            ),
            "learned escape",
        )
        learn = {
            "comparison": "learn/comparison.json",
            "found": "learn/found.json",
            "request": {"thrust_mms2": LEARN_SHOWN[0], "keepout_km": LEARN_SHOWN[1]},
        }

    # The first orbit of the family the browser opens on, carried with the Sun
    # from the default date: seconds, shipped like the rest.
    carried: dict[str, Any] = {}
    opening = ribbons.get(DEFAULT_FAMILY, {})
    if climbs and "file" in opening:
        first = json.loads((demo / opening["file"]).read_text())["members"][0]
        key = f"sun|{first['period_days']:.4f}|{DEFAULT_DEPARTURE_UTC[:10]}"
        file = f"carried/{DEFAULT_FAMILY}-0-sun.json"
        shipped(
            file,
            lambda: carried_document(
                carry_orbit(first["state_nd"], first["period_days"], model="sun")
            ),
            f"carried {DEFAULT_FAMILY} orbit 1 with the Sun",
        )
        carried[key] = {"file": file}

    manifest = {
        "schema": DEMO_SCHEMA,
        "version": __version__,
        "solves": solves,
        "families": ribbons,
        "computed": followed,
        "tubes": flown,
        "trades": compared,
        "transfers": crossed,
        "earth": earth,
        "problems": problems,
        "designs": designed,
        "sweeps": sweeps,
        "sizings": sizings,
        "disposals": disposals,
        "moon_field": moon_field,
        "search": search,
        "carried": carried,
        "robust": robust,
        "learn": learn,
        "keeping": keeping,
        "gateway": gateway,
        "hill": {"gateways_nd": hill_region(3.0, samples=9).gateways, "regimes": regions},
    }
    _write(demo / "manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments. Defaults to the process's own.

    Returns
    -------
    int
        Process exit code: 0 once the site is written.
    """
    parser = argparse.ArgumentParser(
        prog="python -m orbitect.apps.web.demo",
        description="Write the Orbitect viewer as a static site with precomputed results.",
    )
    parser.add_argument("out_dir", type=Path, help="folder to write the site into")
    parser.add_argument(
        "--start",
        action="append",
        metavar="ORBIT",
        help="solve from this start orbit only; repeat for more (default: all)",
    )
    parser.add_argument(
        "--family",
        action="append",
        metavar="FAMILY",
        help="include this orbit family only; repeat for more (default: all)",
    )
    parser.add_argument(
        "--computed",
        action="append",
        metavar="KEY",
        help="also compute this family from the model, such as halo-l2-s, or halo-l2-s.2 "
        "for the family leaving at its third branch point; repeat for more, or give "
        f"'none' (default: {' '.join(DEMO_COMPUTED)})",
    )
    parser.add_argument(
        "--tubes",
        action="append",
        metavar="ORBIT",
        help="fly the tubes of this orbit, a family id and a member counted from 0, such "
        f"as halo-l2-s.m32; repeat for more, or give 'none' (default: {' '.join(DEMO_TUBES)})",
    )
    parser.add_argument(
        "--transfers",
        action="append",
        metavar="FAMILY",
        help="look for free transfers across the Moon from one orbit of this family; repeat "
        f"for more, or give 'none' (default: {' '.join(DEMO_TRANSFERS)})",
    )
    parser.add_argument(
        "--trade",
        action="append",
        metavar="ORBIT",
        help="compare every route from this start orbit; repeat for more, or give 'none' "
        f"(default: {' '.join(DEMO_TRADES)})",
    )
    parser.add_argument(
        "--trade-kind",
        action="append",
        choices=ROUTE_KINDS,
        help="a kind of answer for the trades to look for; repeat for more (default: all)",
    )
    parser.add_argument(
        "--earth-solved",
        action="append",
        metavar="TRIP",
        help="solve and check every option of this Earth trip, such as leo--geo; repeat "
        f"for more, or give 'none' (default: {' '.join(DEMO_EARTH_SOLVED)})",
    )
    parser.add_argument(
        "--design",
        action="append",
        metavar="PAIR",
        help="design the transfer between two shipped orbits, such as "
        "halo_l2_southern--butterfly_northern; repeat for more, or give 'none' "
        f"(default: {' '.join(DEMO_DESIGNS)})",
    )
    parser.add_argument(
        "--refresh-precomputed",
        action="store_true",
        help="solve the shipped answers afresh (the solved Earth trip, the climb questions and "
        "the designed transfers, about twenty minutes) and rewrite them in the package",
    )
    parser.add_argument(
        "--no-problems",
        action="store_true",
        help="leave out the problems page's precomputed answers (twelve solves, about a minute)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=300.0,
        metavar="SECONDS",
        help="longest one solve or one family may take (default: 300)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="solves or families to run at once, each in its own process (default: 1)",
    )
    args = parser.parse_args(argv)
    manifest = export_demo(
        args.out_dir,
        starts=args.start,
        families=args.family,
        computed=None if args.computed is None else [k for k in args.computed if k != "none"],
        tubes=None if args.tubes is None else [k for k in args.tubes if k != "none"],
        transfers=None if args.transfers is None else [k for k in args.transfers if k != "none"],
        trades=None if args.trade is None else [k for k in args.trade if k != "none"],
        trade_kinds=args.trade_kind or ROUTE_KINDS,
        time_limit_s=args.time_limit,
        jobs=args.jobs,
        earth_solved=DEMO_EARTH_SOLVED
        if args.earth_solved is None
        else [k for k in args.earth_solved if k != "none"],
        climbs=not args.no_problems,
        designs=DEMO_DESIGNS if args.design is None else [k for k in args.design if k != "none"],
        refresh=args.refresh_precomputed,
    )
    solved = sum("file" in entry for entry in manifest["solves"].values())
    drawn = sum("file" in entry for entry in manifest["families"].values())
    followed = sum("file" in entry for entry in manifest["computed"].values())
    flown = sum("file" in entry for entry in manifest["tubes"].values())
    compared = sum("file" in entry for entry in manifest["trades"].values())
    print(
        f"Wrote {solved} of {len(manifest['solves'])} solves, {drawn} of "
        f"{len(manifest['families'])} orbit families, {followed} of "
        f"{len(manifest['computed'])} computed families, {flown} of "
        f"{len(manifest['tubes'])} sets of tubes and {compared} of "
        f"{len(manifest['trades'])} trades to {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
