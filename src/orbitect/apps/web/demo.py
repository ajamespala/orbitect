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
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from orbitect import __version__
from orbitect.apps.documents import (
    families_document,
    family_document,
    options_document,
    orbit_document,
    solve_document,
)
from orbitect.apps.missions import (
    DESTINATIONS,
    Mission,
    MissionError,
    browse_family,
    family_infos,
    fly,
)
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.jobs import Browser, Solver
from orbitect.orbits.catalog import list_orbits

__all__ = ["DEMO_SCHEMA", "MODE_TAG", "export_demo", "main", "solve_key"]

DEMO_SCHEMA = "orbitect.demo/1"

MODE_TAG = '<meta name="orbitect-mode" content="demo" />'
"""The line added to ``index.html`` that switches the page to precomputed results."""

_VIEWPORT = '<meta name="viewport"'


def solve_key(start: str, destination: str) -> str:
    """Return the manifest key of a precomputed solve."""
    return f"{start}|{destination}"


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Strict JSON: a NaN or an infinity would not load in a browser.
    path.write_text(json.dumps(document, allow_nan=False, separators=(",", ":")))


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


def _family_one(task: tuple[Browser, str, float]) -> _Outcome:
    """Measure one family; return its document or its error, and a line for the log."""
    browser, family_id, time_limit_s = task
    began = time.monotonic()
    document: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    try:
        ribbon = browser(family_id, time_limit_s=time_limit_s)
    except MissionError as failure:
        error = {"code": failure.code, "message": failure.message}
        outcome = f"none ({failure.code})"
    else:
        document = family_document(ribbon)
        outcome = f"{len(ribbon)} orbits"
    seconds = time.monotonic() - began
    return document, error, f"family {family_id}: {outcome} ({seconds:.0f} s)"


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
    solver: Solver = fly,
    browser: Browser = browse_family,
    time_limit_s: float = 300.0,
    jobs: int = 1,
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
    solver : Solver
        What solves a mission. Defaults to the real engine.
    browser : Browser
        What measures a family of orbits. Defaults to the real engine.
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
        If a name in ``starts`` is not a shipped orbit, or one in ``families``
        is not a family.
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
    family_tasks = [(browser, name, time_limit_s) for name in chosen_families]
    ribbons: dict[str, dict[str, Any]] = {}
    with _workers(jobs) as run:
        for (_, name, _), (document, error, line) in zip(
            family_tasks, run(_family_one, family_tasks), strict=True
        ):
            if document is None:
                ribbons[name] = {"error": error}
            else:
                file = f"families/{name}.json"
                _write(demo / file, document)
                ribbons[name] = {"file": file}
            log(line)

    manifest = {
        "schema": DEMO_SCHEMA,
        "version": __version__,
        "solves": solves,
        "families": ribbons,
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
        time_limit_s=args.time_limit,
        jobs=args.jobs,
    )
    solved = sum("file" in entry for entry in manifest["solves"].values())
    drawn = sum("file" in entry for entry in manifest["families"].values())
    print(
        f"Wrote {solved} of {len(manifest['solves'])} solves and {drawn} of "
        f"{len(manifest['families'])} orbit families to {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
