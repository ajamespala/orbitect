"""The static demo: the viewer's files plus precomputed answers, with no server."""

import json
from pathlib import Path

import pytest

from orbitect.apps.documents import SOLVE_SCHEMA, options_document, orbit_document
from orbitect.apps.missions import DESTINATIONS, Mission
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.demo import DEMO_SCHEMA, MODE_TAG, export_demo, main, solve_key
from orbitect.orbits.catalog import list_orbits

from stub_solver import StubSolver, finds_nothing


def strict(path: Path) -> dict:
    """Load JSON the way a browser would: NaN and infinity are errors."""

    def refuse(token: str) -> float:
        raise ValueError(f"{token} is not JSON")

    return json.loads(path.read_text(), parse_constant=refuse)


@pytest.fixture
def site(tmp_path: Path, stub: StubSolver) -> Path:
    lines: list[str] = []
    export_demo(
        tmp_path,
        starts=["halo_l2_southern", "low_prograde_eastern"],
        solver=stub,
        log=lines.append,
    )
    (tmp_path / "log.txt").write_text("\n".join(lines))
    return tmp_path


def test_site_has_the_viewer_and_the_demo_switch(site: Path) -> None:
    for file in STATIC_DIR.rglob("*"):
        if file.is_file() and file.name != "index.html":
            copied = site / file.relative_to(STATIC_DIR)
            assert copied.read_bytes() == file.read_bytes(), file.name
    page = (site / "index.html").read_text()
    assert page.count(MODE_TAG) == 1
    # Everything but that one line is the viewer's own page.
    assert page.replace(f"{MODE_TAG}\n    ", "") == (STATIC_DIR / "index.html").read_text()
    # The source page is not a demo.
    assert "orbitect-mode" not in (STATIC_DIR / "index.html").read_text()


def test_site_has_options_and_every_orbit(site: Path) -> None:
    assert strict(site / "demo/options.json") == json.loads(json.dumps(options_document()))
    for name in list_orbits():
        document = strict(site / f"demo/orbits/{name}.json")
        assert document["id"] == name
    halo = strict(site / "demo/orbits/halo_l2_southern.json")
    assert halo == json.loads(json.dumps(orbit_document("halo_l2_southern")))


def test_manifest_lists_each_solve_or_its_reason(site: Path, stub: StubSolver) -> None:
    manifest = strict(site / "demo/manifest.json")
    assert manifest["schema"] == DEMO_SCHEMA
    assert list(manifest["solves"]) == [
        solve_key(start, destination)
        for start in ("halo_l2_southern", "low_prograde_eastern")
        for destination in DESTINATIONS
    ]
    for destination in DESTINATIONS:
        solved = manifest["solves"][solve_key("halo_l2_southern", destination)]
        document = strict(site / "demo" / solved["file"])
        assert document["schema"] == SOLVE_SCHEMA
        assert document["request"]["destination"] == destination
        assert document["summary"]["passed"] is True
        # The low lunar orbit starts inside the default keep-out zone.
        refused = manifest["solves"][solve_key("low_prograde_eastern", destination)]
        assert refused["error"]["code"] == "start_in_keepout"
        assert "keep-out zone" in refused["error"]["message"]
    # Solved with the default vehicle and limits, which is what the page will ask for.
    assert stub.calls == [
        Mission(start="halo_l2_southern", destination=destination) for destination in DESTINATIONS
    ]
    assert sorted(p.name for p in (site / "demo/solves").iterdir()) == [
        "halo_l2_southern--leave_and_stay_out.json",
        "halo_l2_southern--leave_earth_moon.json",
    ]


NOTHING_FOUND = {
    "error": {
        "code": "no_trajectory",
        "message": "No trajectory was found. Try a longer flight, more thrust or a smaller "
        "keep-out zone.",
    }
}


def test_a_solve_that_finds_nothing_is_recorded_with_its_reason(tmp_path: Path) -> None:
    manifest = export_demo(
        tmp_path, starts=["halo_l2_southern"], solver=finds_nothing, log=lambda _: None
    )
    assert manifest["solves"][solve_key("halo_l2_southern", "leave_earth_moon")] == NOTHING_FOUND
    assert not (tmp_path / "demo/solves").exists()


def test_solves_can_run_in_parallel_processes(tmp_path: Path) -> None:
    lines: list[str] = []
    starts = ["distant_retrograde", "low_prograde_eastern", "halo_l2_southern"]
    manifest = export_demo(tmp_path, starts=starts, solver=finds_nothing, jobs=2, log=lines.append)
    # Same manifest, in the same order, as one at a time.
    assert manifest == export_demo(
        tmp_path / "again", starts=starts, solver=finds_nothing, log=lambda _: None
    )
    assert list(manifest["solves"]) == [
        solve_key(start, destination) for start in starts for destination in DESTINATIONS
    ]
    assert manifest["solves"][solve_key("distant_retrograde", "leave_earth_moon")] == NOTHING_FOUND
    refused = manifest["solves"][solve_key("low_prograde_eastern", "leave_and_stay_out")]
    assert refused["error"]["code"] == "start_in_keepout"
    assert [line.split(":")[0] for line in lines] == [
        f"{start} -> {destination}" for start in starts for destination in DESTINATIONS
    ]
    with pytest.raises(ValueError, match="jobs must be at least 1"):
        export_demo(tmp_path, solver=finds_nothing, jobs=0)


def test_export_reports_each_solve_and_can_be_repeated(site: Path, stub: StubSolver) -> None:
    log = (site / "log.txt").read_text().splitlines()
    assert len(log) == 4
    assert log[0].startswith("halo_l2_southern -> leave_earth_moon: 264.6 m/s, pass")
    assert log[2].startswith("low_prograde_eastern -> leave_earth_moon: none (start_in_keepout)")
    # A second export into the same folder replaces the data and keeps one switch.
    (site / "demo/stale.json").write_text("{}")
    (site / "CNAME").write_text("example.org")
    export_demo(site, starts=["halo_l2_southern"], solver=stub, log=lambda _: None)
    assert not (site / "demo/stale.json").exists()
    assert (site / "CNAME").read_text() == "example.org"
    assert (site / "index.html").read_text().count(MODE_TAG) == 1
    assert len(strict(site / "demo/manifest.json")["solves"]) == 2


def test_unknown_start_is_refused_before_anything_is_written(
    tmp_path: Path, stub: StubSolver
) -> None:
    target = tmp_path / "site"
    with pytest.raises(KeyError, match="unknown orbit 'atlantis'"):
        export_demo(target, starts=["atlantis"], solver=stub)
    assert not target.exists() and stub.calls == []


def test_command_line_exports_the_chosen_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: dict = {}

    def fake_export(
        out_dir: Path, *, starts: list[str] | None, time_limit_s: float, jobs: int
    ) -> dict:
        asked.update(out_dir=out_dir, starts=starts, time_limit_s=time_limit_s, jobs=jobs)
        return {"solves": {"a|b": {"file": "x"}, "c|d": {"error": {}}}}

    monkeypatch.setattr("orbitect.apps.web.demo.export_demo", fake_export)
    assert main([str(tmp_path), "--start", "halo_l2_southern", "--start", "lyapunov_l1"]) == 0
    assert asked == {
        "out_dir": tmp_path,
        "starts": ["halo_l2_southern", "lyapunov_l1"],
        "time_limit_s": 300.0,
        "jobs": 1,
    }
    assert f"Wrote 1 of 2 solves to {tmp_path}" in capsys.readouterr().out
    # With no --start, every orbit is solved.
    main([str(tmp_path), "--time-limit", "45", "--jobs", "4"])
    assert asked["starts"] is None and asked["time_limit_s"] == 45.0 and asked["jobs"] == 4


def test_demo_module_does_not_need_the_web_extra() -> None:
    # The Pages build installs only the docs extra, so the exporter must not
    # pull in FastAPI or uvicorn.
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['fastapi'] = None; sys.modules['uvicorn'] = None; "
        "import orbitect.apps.web.demo"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
