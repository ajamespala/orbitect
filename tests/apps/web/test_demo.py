"""The static demo: the viewer's files plus precomputed answers, with no server."""

import json
import shutil
from pathlib import Path

import pytest

from orbitect.apps.documents import (
    FAMILY_SCHEMA,
    HILL_SCHEMA,
    SOLVE_SCHEMA,
    TRANSFERS_SCHEMA,
    families_document,
    family_document,
    options_document,
    orbit_document,
)
from orbitect.apps.missions import DESTINATIONS, FamilyRibbon, Mission, MissionResult
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.demo import (
    DEMO_COMPUTED,
    DEMO_SCHEMA,
    DEMO_TRADES,
    DEMO_TUBES,
    MODE_TAG,
    computed_key,
    export_demo,
    main,
    solve_key,
    tubes_key,
)
from orbitect.orbits.catalog import list_orbits

from stub_solver import StubBrowser, StubSolver, finds_no_family, finds_nothing


def strict(path: Path) -> dict:
    """Load JSON the way a browser would: NaN and infinity are errors."""

    def refuse(token: str) -> float:
        raise ValueError(f"{token} is not JSON")

    return json.loads(path.read_text(), parse_constant=refuse)


@pytest.fixture
def site(tmp_path: Path, stub: StubSolver, stub_browser: StubBrowser, flier, comparer) -> Path:
    lines: list[str] = []
    export_demo(
        tmp_path,
        starts=["halo_l2_southern", "low_prograde_eastern"],
        families=["dro", "short-l5"],
        computed=["halo-l2-s", "halo-l2-s.2"],
        tubes=["dro.m3", "short-l5.m0"],
        trade_kinds=["direct", "aimed"],
        solver=stub,
        browser=stub_browser,
        flier=flier,
        comparer=comparer,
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


def test_site_has_the_family_menu_and_each_family_or_its_reason(
    site: Path, ribbon: FamilyRibbon, stub_browser: StubBrowser
) -> None:
    assert strict(site / "demo/families.json") == json.loads(json.dumps(families_document()))
    manifest = strict(site / "demo/manifest.json")
    assert manifest["families"] == {
        "dro": {"file": "families/dro.json"},
        "short-l5": {
            "error": {
                "code": "time_limit",
                "message": "No trajectory was found within 300 seconds, so the search "
                "was stopped.",
            }
        },
    }
    document = strict(site / "demo/families/dro.json")
    assert document["schema"] == FAMILY_SCHEMA
    assert document == json.loads(json.dumps(family_document(ribbon)))
    assert [p.name for p in (site / "demo/families").iterdir()] == ["dro.json"]
    assert stub_browser.calls == ["dro", "short-l5", "halo-l2-s", "halo-l2-s"]


def test_site_has_the_computed_families_asked_for(site: Path, stub_browser: StubBrowser) -> None:
    manifest = strict(site / "demo/manifest.json")
    assert manifest["computed"] == {
        "halo-l2-s": {"file": "computed/halo-l2-s.json"},
        "halo-l2-s.2": {"file": "computed/halo-l2-s.2.json"},
    }
    assert strict(site / "demo/computed/halo-l2-s.2.json")["schema"] == FAMILY_SCHEMA
    # The catalog families first, then each computed one with the branch points taken.
    assert stub_browser.asked[2:] == [
        {"source": "computed", "branch": [], "max_members": 60},
        {"source": "computed", "branch": [2], "max_members": 60},
    ]
    assert computed_key("halo-l2-s") == "halo-l2-s"
    assert computed_key("halo-l2-s", [2, 0]) == "halo-l2-s.2.0"
    # What a demo carries by default: two families and one branch off each.
    assert DEMO_COMPUTED == (
        "halo-l2-s",
        "halo-l2-s.2",
        "lyapunov-l2",
        "lyapunov-l2.0",
        "lyapunov-l1",
    )


def test_site_has_the_tubes_asked_for(site: Path, ribbon: FamilyRibbon, flier) -> None:
    manifest = strict(site / "demo/manifest.json")
    assert list(manifest["tubes"]) == [
        "dro.m3.unstable",
        "dro.m3.stable",
        "short-l5.m0.unstable",
        "short-l5.m0.stable",
    ]
    assert manifest["tubes"]["dro.m3.stable"] == {"file": "tubes/dro.m3.stable.json"}
    assert strict(site / "demo/tubes/dro.m3.unstable.json")["schema"] == "orbitect.manifold/1"
    # Tubes of a family that could not be measured carry the family's reason.
    assert manifest["tubes"]["short-l5.m0.unstable"]["error"]["code"] == "time_limit"
    # Each is flown from the orbit as the family's document has it, both ways.
    member = ribbon.members[3]
    assert [asked["kind"] for asked in flier.asked] == ["unstable", "stable"]
    assert flier.asked[0]["state"] == list(member.orbit.x0)
    assert flier.asked[0]["period_days"] == member.orbit.period_days
    assert flier.asked[0]["name"] == "Distant retrograde orbits, orbit 4"
    assert tubes_key("halo-l2-s", 32, "stable") == "halo-l2-s.m32.stable"
    assert DEMO_TUBES == ("halo-l2-s.m0", "halo-l2-s.m32")


def test_site_has_the_trade_of_the_reference_trip(site: Path, comparer) -> None:
    manifest = strict(site / "demo/manifest.json")
    # By default the trade is made for the reference halo, if it is among the starts.
    assert DEMO_TRADES == ("halo_l2_southern",)
    assert manifest["trades"] == {
        "halo_l2_southern|leave_earth_moon": {
            "file": "trades/halo_l2_southern--leave_earth_moon.json"
        }
    }
    document = strict(site / "demo/trades/halo_l2_southern--leave_earth_moon.json")
    assert document["schema"] == "orbitect.trade/1"
    assert comparer.asked == [
        {
            "mission": Mission(),
            "kinds": ("direct", "aimed"),
            # Five of the export's 300-second limits.
            "time_limit_s": 1500.0,
        }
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
        tmp_path,
        starts=["halo_l2_southern"],
        families=[],
        computed=[],
        trades=[],
        solver=finds_nothing,
        log=lambda _: None,
    )
    assert manifest["solves"][solve_key("halo_l2_southern", "leave_earth_moon")] == NOTHING_FOUND
    assert not (tmp_path / "demo/solves").exists()


def test_solves_can_run_in_parallel_processes(tmp_path: Path) -> None:
    lines: list[str] = []
    starts = ["distant_retrograde", "low_prograde_eastern", "halo_l2_southern"]
    chosen = {"starts": starts, "families": ["dro", "halo-l2-s"], "computed": ["dro.0"]}
    chosen["trades"] = []
    stand_ins = {"solver": finds_nothing, "browser": finds_no_family}
    manifest = export_demo(tmp_path, **chosen, **stand_ins, jobs=2, log=lines.append)
    # Same manifest, in the same order, as one at a time.
    assert manifest == export_demo(tmp_path / "again", **chosen, **stand_ins, log=lambda _: None)
    assert list(manifest["families"]) == ["dro", "halo-l2-s"]
    assert manifest["families"]["dro"]["error"]["code"] == "no_family"
    assert manifest["computed"]["dro.0"]["error"]["code"] == "no_family"
    assert list(manifest["solves"]) == [
        solve_key(start, destination) for start in starts for destination in DESTINATIONS
    ]
    assert manifest["solves"][solve_key("distant_retrograde", "leave_earth_moon")] == NOTHING_FOUND
    refused = manifest["solves"][solve_key("low_prograde_eastern", "leave_and_stay_out")]
    assert refused["error"]["code"] == "start_in_keepout"
    assert [line.split(":")[0] for line in lines] == [
        *(f"{start} -> {destination}" for start in starts for destination in DESTINATIONS),
        "family dro",
        "family halo-l2-s",
        "computed dro.0",
        "hill regions",
        "earth trips",
        "problems",
        "designs",
        "sweep escape--single (shipped)",
        "sweeps",
        "sizings",
        "disposals",
    ]
    with pytest.raises(ValueError, match="jobs must be at least 1"):
        export_demo(tmp_path, solver=finds_nothing, browser=finds_no_family, jobs=0)


def test_export_reports_each_solve_and_can_be_repeated(site: Path, stub: StubSolver) -> None:
    log = (site / "log.txt").read_text().splitlines()
    assert len(log) == 19
    assert log[13] == "problems: 0"
    assert log[14] == "designs: 0"
    # The month of departure dates is shipped and copied, never solved here.
    assert log[15:] == [
        "sweep escape--single (shipped)",
        "sweeps: 1",
        "sizings: 0",
        "disposals: 0",
    ]
    assert log[11] == "hill regions: 5"
    # Every pair of named Earth orbits, as closed forms; none solved unless asked.
    assert log[12] == "earth trips: 3"
    manifest = json.loads((site / "demo" / "manifest.json").read_text())
    assert manifest["earth"] == {
        key: {"file": f"earth/{key}.json"} for key in ("leo--meo", "leo--geo", "meo--geo")
    }
    earth = json.loads((site / "demo" / "earth" / "leo--geo.json").read_text())
    assert earth["schema"] == "orbitect.earth/1" and earth["summary"]["solved"] == 0
    assert log[10].startswith("trade halo_l2_southern -> leave_earth_moon: 1 answers")
    assert log[8].startswith("tubes dro.m3.unstable: 16 trajectories")
    assert log[6].startswith("computed halo-l2-s: 8 orbits")
    assert log[7].startswith("computed halo-l2-s.2: 8 orbits")
    assert log[0].startswith("halo_l2_southern -> leave_earth_moon: 264.6 m/s, pass")
    assert log[2].startswith("low_prograde_eastern -> leave_earth_moon: none (start_in_keepout)")
    assert log[4].startswith("family dro: 8 orbits")
    assert log[5].startswith("family short-l5: none (time_limit)")
    # A second export into the same folder replaces the data and keeps one switch.
    (site / "demo/stale.json").write_text("{}")
    (site / "CNAME").write_text("example.org")
    export_demo(
        site,
        starts=["halo_l2_southern"],
        families=[],
        computed=[],
        trades=[],
        solver=stub,
        log=lambda _: None,
    )
    assert not (site / "demo/stale.json").exists()
    assert not (site / "demo/families").exists() and not (site / "demo/computed").exists()
    assert (site / "CNAME").read_text() == "example.org"
    assert (site / "index.html").read_text().count(MODE_TAG) == 1
    assert len(strict(site / "demo/manifest.json")["solves"]) == 2


def test_unknown_start_is_refused_before_anything_is_written(
    tmp_path: Path, stub: StubSolver
) -> None:
    target = tmp_path / "site"
    with pytest.raises(KeyError, match="unknown orbit 'atlantis'"):
        export_demo(target, starts=["atlantis"], solver=stub)
    with pytest.raises(KeyError, match="unknown family 'atlantis'"):
        export_demo(target, starts=[], families=["atlantis"], solver=stub)
    for key in ("atlantis", "halo-l2-s.two", "halo-l2-s/2"):
        with pytest.raises(KeyError, match="unknown computed family"):
            export_demo(target, starts=[], families=[], computed=[key], solver=stub)
    for key in ("atlantis.m0", "dro", "dro.mx"):
        with pytest.raises(KeyError, match="for tubes"):
            export_demo(target, starts=[], families=["dro"], computed=[], tubes=[key], solver=stub)
    with pytest.raises(KeyError, match="need the family 'dro'"):
        export_demo(target, starts=[], families=[], computed=[], tubes=["dro.m0"], solver=stub)
    assert not target.exists() and stub.calls == []


def test_command_line_exports_the_chosen_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: dict = {}

    def fake_export(out_dir: Path, **chosen: object) -> dict:
        asked.clear()
        asked.update(out_dir=out_dir, **chosen)
        return {
            "solves": {"a|b": {"file": "x"}, "c|d": {"error": {}}},
            "families": {"dro": {"file": "y"}},
            "computed": {"dro": {"error": {}}},
            "tubes": {"dro.m0.unstable": {"file": "z"}},
            "trades": {},
        }

    monkeypatch.setattr("orbitect.apps.web.demo.export_demo", fake_export)
    chosen = ["--start", "halo_l2_southern", "--start", "lyapunov_l1", "--family", "dro"]
    assert main([str(tmp_path), *chosen]) == 0
    assert asked == {
        "out_dir": tmp_path,
        "starts": ["halo_l2_southern", "lyapunov_l1"],
        "families": ["dro"],
        "computed": None,
        "tubes": None,
        "transfers": None,
        "trades": None,
        "trade_kinds": ("direct", "instant", "scanned", "shooting", "aimed"),
        "time_limit_s": 300.0,
        "jobs": 1,
        "earth_solved": ("leo--geo",),
        "climbs": True,
        "designs": ("halo_l2_southern--butterfly_northern", "nrho_9_2_l2_southern--low_lunar"),
        "refresh": False,
    }
    wrote = "Wrote 1 of 2 solves, 1 of 1 orbit families, 0 of 1 computed families, 1 of 1"
    assert f"{wrote} sets of tubes and 0 of 0 trades to {tmp_path}" in capsys.readouterr().out
    # With no --start and no --family, everything is included.
    main([str(tmp_path), "--time-limit", "45", "--jobs", "4"])
    assert asked["starts"] is None and asked["families"] is None
    assert asked["time_limit_s"] == 45.0 and asked["jobs"] == 4
    # The solved Earth trips can be chosen, or switched off.
    main([str(tmp_path), "--earth-solved", "none"])
    assert asked["earth_solved"] == []
    main([str(tmp_path), "--no-problems"])
    assert asked["climbs"] is False
    main([str(tmp_path), "--design", "none"])
    assert asked["designs"] == []
    main([str(tmp_path), "--refresh-precomputed"])
    assert asked["refresh"] is True
    # Computed families can be chosen, or switched off.
    main([str(tmp_path), "--computed", "halo-l2-s", "--computed", "halo-l2-s.2"])
    assert asked["computed"] == ["halo-l2-s", "halo-l2-s.2"]
    main([str(tmp_path), "--computed", "none", "--tubes", "none"])
    assert asked["computed"] == [] and asked["tubes"] == []
    main([str(tmp_path), "--tubes", "halo-l2-s.m32"])
    assert asked["tubes"] == ["halo-l2-s.m32"]
    main([str(tmp_path), "--trade", "none"])
    assert asked["trades"] == []
    main(
        [
            str(tmp_path),
            "--trade",
            "lyapunov_l1",
            "--trade-kind",
            "direct",
            "--trade-kind",
            "aimed",
        ]
    )
    assert asked["trades"] == ["lyapunov_l1"] and asked["trade_kinds"] == ["direct", "aimed"]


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


def test_site_has_one_hill_region_for_each_range_of_energy(site: Path) -> None:
    manifest = json.loads((site / "demo" / "manifest.json").read_text())
    hill = manifest["hill"]
    assert list(hill["regimes"]) == ["closed", "L1", "L2", "L3", "L4"]
    sizes = []
    for regime, entry in hill["regimes"].items():
        path = site / "demo" / entry["file"]
        document = json.loads(path.read_text())
        assert document["schema"] == HILL_SCHEMA and document["exact"] is False
        assert document["jacobi_nd"] == entry["jacobi_nd"]
        assert sum(document["open"].values()) == {"closed": 0, "L1": 1, "L2": 2, "L3": 3}.get(
            regime, 5
        )
        sizes.append(path.stat().st_size)
    # The five together stay under 2.5 MB, 2.0 MB as made.
    assert sum(sizes) < 2.5e6
    assert hill["gateways_nd"]["L1"] > hill["gateways_nd"]["L2"]


def test_site_has_the_transfers_of_the_orbit_nearest_the_chosen_energy(
    tmp_path: Path, stub: StubSolver, stub_browser: StubBrowser, l1_transfers
) -> None:
    asked: list[tuple] = []

    def find_at_once(state, period_days, family, **settings):
        asked.append((family, period_days))
        return l1_transfers

    manifest = export_demo(
        tmp_path,
        starts=["halo_l2_southern"],
        families=["lyapunov-l1"],
        computed=[],
        tubes=[],
        trades=[],
        transfers=["lyapunov-l1"],
        solver=stub,
        browser=stub_browser,
        finder=find_at_once,
        log=lambda line: None,
    )
    ((key, entry),) = manifest["transfers"].items()
    assert entry["family"] == "lyapunov-l1" and entry["source"] == "catalog"
    assert key == f"lyapunov-l1.m{entry['member']}"
    members = json.loads((tmp_path / "demo" / "families" / "lyapunov-l1.json").read_text())
    jacobis = [member["jacobi_nd"] for member in members["members"]]
    assert entry["member"] == min(range(len(jacobis)), key=lambda k: abs(jacobis[k] - 3.15))
    document = json.loads((tmp_path / "demo" / entry["file"]).read_text())
    assert document["schema"] == TRANSFERS_SCHEMA
    assert document["request"]["member"] == entry["member"]
    assert document["request"]["source"] == "catalog"
    assert asked == [("lyapunov-l1", members["members"][entry["member"]]["period_days"])]


def test_transfers_need_a_family_with_a_partner(
    tmp_path: Path, stub: StubSolver, stub_browser: StubBrowser
) -> None:
    with pytest.raises(KeyError, match="no partner across the Moon"):
        export_demo(
            tmp_path,
            starts=["halo_l2_southern"],
            families=["dro"],
            computed=[],
            tubes=[],
            trades=[],
            transfers=["dro"],
            solver=stub,
            browser=stub_browser,
            log=lambda line: None,
        )


QUESTIONS_SHIPPED = tuple(
    f"problems/{question}--{power}.json"
    for question in ("choose", "budget", "whole", "phases")
    for power in ("lower", "standard", "higher")
)


def test_slow_answers_are_shipped_and_copied_not_solved(tmp_path: Path) -> None:
    # The minutes-long answers come from the package's precomputed files: the
    # demo copies them, so the docs build stays fast.
    from orbitect.apps.web.demo import PRECOMPUTED_DIR

    # Every shipped answer is there, as in the package, so nothing is solved;
    # the questions are replaced by markers to show they are copied.
    shipped = tmp_path / "shipped"
    shutil.copytree(PRECOMPUTED_DIR, shipped)
    for name in QUESTIONS_SHIPPED:
        stored = shipped / name
        stored.parent.mkdir(parents=True, exist_ok=True)
        stored.write_text(json.dumps({"schema": "orbitect.problem/1", "marker": name}))
    lines: list[str] = []
    manifest = export_demo(
        tmp_path / "site",
        starts=[],
        families=[],
        computed=[],
        tubes=[],
        transfers=[],
        trades=[],
        climbs=True,
        precomputed=shipped,
        log=lines.append,
    )
    copied = tmp_path / "site" / "demo" / QUESTIONS_SHIPPED[0]
    assert json.loads(copied.read_text())["marker"] == QUESTIONS_SHIPPED[0]
    assert "problem choose--lower (shipped)" in lines
    assert len(manifest["problems"]) == 12
    for heavy in (
        "gateway mission",
        "moon field degree 4",
        "sizing escape",
        "disposal halo_l2_southern",
    ):
        assert f"{heavy} (shipped)" in lines, heavy
    # Everything the default demo needs is shipped with the package.
    for name in (
        "earth/leo--geo.solved.json",
        "designs/halo_l2_southern--butterfly_northern.json",
        "designs/nrho_9_2_l2_southern--low_lunar.json",
        *QUESTIONS_SHIPPED,
    ):
        assert (PRECOMPUTED_DIR / name).exists(), name


def test_the_shipped_answers_match_todays_documents() -> None:
    # A shipped answer goes stale when its document changes: same schema, same
    # keys as one built now, or refresh them with --refresh-precomputed.
    from orbitect.apps.documents import earth_document, problem_document
    from orbitect.apps.missions import Climb, earth_trade, solve_climb
    from orbitect.apps.web.demo import PRECOMPUTED_DIR

    def stored(name: str) -> dict:
        return json.loads((PRECOMPUTED_DIR / name).read_text())

    fresh = problem_document(solve_climb(Climb("choose", 0.2)))
    shipped = stored("problems/choose--standard.json")
    assert shipped["schema"] == fresh["schema"] and set(shipped) == set(fresh)
    assert set(shipped["answers"][0]) == set(fresh["answers"][0])
    assert shipped["answers"][0]["propellant_kg"] == pytest.approx(
        fresh["answers"][0]["propellant_kg"], rel=1e-3
    )
    earth = stored("earth/leo--geo.solved.json")
    closed = earth_document(earth_trade())
    assert earth["schema"] == closed["schema"] and set(earth) == set(closed)
    assert earth["summary"]["solved"] >= 1
    plan = stored("disposal/halo_l2_southern.json")
    assert plan["schema"] == "orbitect.disposal/1" and plan["options"]
    found = [option for option in plan["options"] if option["found"] and option["coasts"]]
    assert found and all(len(option["coasts"]) == 8 for option in found)
    assert {"sun_phase_deg", "coast", "gateway_margin"} <= set(found[0]["coasts"][0])
    sizing = stored("sizing/escape.json")
    assert sizing["schema"] == "orbitect.sizing/1" and sizing["summary"]["passed"]
    assert sizing["summary"]["chosen_ms"] == pytest.approx(3193.0, abs=5.0)
    assert {"role", "exhaust_velocity_ms", "converged", "propellant_kg"} <= set(
        sizing["solves"][0]
    )
    sweep = stored("sweeps/escape--single.json")
    assert sweep["schema"] == "orbitect.sweep/1" and len(sweep["points"]) == 8
    assert {"date", "converged", "delta_v_ms", "flight_days", "change_ms", "passed"} <= set(
        sweep["points"][0]
    )
    for name in (
        "designs/halo_l2_southern--butterfly_northern.json",
        "designs/nrho_9_2_l2_southern--low_lunar.json",
    ):
        design = stored(name)
        assert design["schema"] == "orbitect.orbit-transfer/1"
        assert {"departure", "arrival", "options", "summary", "low_energy"} <= set(design)
        assert design["options"], name


def test_the_shipped_moon_field_answer_matches_todays_document(result: MissionResult) -> None:
    # The default mission solved again with the Moon's measured gravity, shipped
    # because it takes about a minute; same keys as a solve document built now.
    from orbitect.apps.documents import solve_document
    from orbitect.apps.web.demo import MOON_FIELD_SHOWN, PRECOMPUTED_DIR

    shipped = json.loads((PRECOMPUTED_DIR / "solves" / "moon-field.json").read_text())
    fresh = solve_document(result)
    assert shipped["schema"] == fresh["schema"] and set(shipped) == set(fresh)
    assert shipped["request"]["options"]["moon_field_degree"] == MOON_FIELD_SHOWN
    field = shipped["moon_field"]
    assert field["found"] and field["passed"] and field["same_route"]
    assert field["delta_v_ms"] == pytest.approx(fresh["summary"]["delta_v_ms"], abs=0.01)
