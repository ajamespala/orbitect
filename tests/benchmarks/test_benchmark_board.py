"""The published board: a stored run, read back and rendered for the docs."""

import json
from pathlib import Path

import pytest

from orbitect.benchmarks import BENCHMARKS, load_board, run_all, save_board
from orbitect.benchmarks.board import BOARD_FIELDS, board_markdown

STORED = Path(__file__).resolve().parents[2] / "docs" / "data" / "benchmarks.json"


def test_a_run_round_trips_through_the_board(tmp_path: Path) -> None:
    run = run_all(["bryson_denham", "goddard"])
    written = save_board(run, tmp_path / "board.json", version="test")
    read = load_board(tmp_path / "board.json")
    assert read == written
    assert [r["name"] for r in read.rows()] == ["bryson_denham", "goddard"]
    assert read.summary()["passed"] == 2 and read.summary()["version"] == "test"
    text = board_markdown(read)
    assert text.count("\n| ") == 3  # a separator and two rows
    assert "Bryson-Denham" in text and "2 of 2 pass" in text


def test_a_board_with_a_missing_field_is_refused(tmp_path: Path) -> None:
    run = run_all(["bryson_denham"])
    path = tmp_path / "board.json"
    save_board(run, path)
    data = json.loads(path.read_text())
    del data["rows"][0]["our_value"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="our_value"):
        load_board(path)


def test_the_stored_board_covers_every_benchmark_and_renders() -> None:
    board = load_board(STORED)
    assert [r["name"] for r in board.rows()] == [b.name for b in BENCHMARKS]
    assert board.complete
    for row in board.rows():
        assert set(BOARD_FIELDS) <= set(row)
        assert row["agrees"] and row["feasibility"] == "pass", row["name"]
    assert "pass outright" in board_markdown(board)


def test_the_stored_board_holds_the_published_values_of_today() -> None:
    # A changed published value or source must come with a refreshed board.
    stored = {r["name"]: r for r in load_board(STORED).rows()}
    for spec in BENCHMARKS:
        assert stored[spec.name]["published_value"] == pytest.approx(spec.published, rel=1e-12)
        assert stored[spec.name]["source"] == spec.source
