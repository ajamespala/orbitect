"""The viewer's coverage table: every call the engine offers the front end has a row."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
SECTION = re.compile(r"^## For the front end\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)
COVERAGE = re.compile(r"^## What the viewer covers\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)
# A call as the engine's tables write it: `name(...)`, or a bare `name` for a setting.
CALL = re.compile(r"`([A-Za-z_][\w.]*)(?:\(|`)")

# Stages whose gate is ticked in the roadmap. None of their rows may still be planned.
FINISHED = ("F1",)


def engine_calls() -> dict[str, str]:
    """Every call named in a "For the front end" section, with the page it is on."""
    calls: dict[str, str] = {}
    for page in sorted(DOCS.glob("*.md")):
        if page.name == "viewer.md":
            continue
        for section in SECTION.findall(page.read_text()):
            for line in section.splitlines():
                if line.startswith("| `"):
                    for name in CALL.findall(line.split("|")[1]):
                        calls.setdefault(name, page.name)
    return calls


def coverage_rows() -> dict[str, str]:
    """The coverage table: each call with what the viewer says about it."""
    section = COVERAGE.search((DOCS / "viewer.md").read_text())
    assert section, "docs/viewer.md has no coverage table"
    rows: dict[str, str] = {}
    for line in section.group(1).splitlines():
        if line.startswith("| `"):
            _, call, where, *_ = line.split("|")
            for name in CALL.findall(call):
                rows[name] = where.strip()
    return rows


def test_the_engine_offers_calls_on_at_least_two_pages() -> None:
    calls = engine_calls()
    assert {"families.md", "guide.md"} <= set(calls.values())
    assert {"compute_family", "manifold", "solve", "scan_burns"} <= set(calls)


@pytest.mark.parametrize("call", sorted(engine_calls()))
def test_every_engine_call_has_a_row(call: str) -> None:
    rows = coverage_rows()
    assert call in rows, (
        f"{call} is in the 'For the front end' section of docs/{engine_calls()[call]} "
        "but has no row in the coverage table of docs/viewer.md"
    )


def test_every_row_says_shown_planned_or_why_not() -> None:
    for call, where in coverage_rows().items():
        assert re.match(r"^(Shown\. |Planned, F\d\. |Stays out\. )\S", where), (call, where)


def test_no_row_of_a_finished_stage_is_still_planned() -> None:
    for call, where in coverage_rows().items():
        for stage in FINISHED:
            assert not where.startswith(f"Planned, {stage}."), (call, where)


def test_no_row_names_a_call_the_engine_does_not_offer() -> None:
    # A row left behind after a call is renamed would hide the new name's gap.
    assert set(coverage_rows()) <= set(engine_calls())
