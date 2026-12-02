"""The published notebooks are the docs pages' worked examples, cell for cell."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_notebooks", ROOT / "tools" / "make_notebooks.py"
)
assert spec is not None and spec.loader is not None
make_notebooks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_notebooks)


@pytest.mark.parametrize("page", sorted(make_notebooks.NOTEBOOKS))
def test_notebook_matches_its_docs_page(page: str) -> None:
    path = ROOT / "docs" / "notebooks" / make_notebooks.NOTEBOOKS[page]
    assert path.exists(), f"run python tools/make_notebooks.py to write {path.name}"
    assert path.read_text() == make_notebooks.notebook(page), (
        f"{path.name} is out of date: run python tools/make_notebooks.py"
    )


@pytest.mark.parametrize("page", sorted(make_notebooks.NOTEBOOKS))
def test_notebook_holds_every_example_in_order(page: str) -> None:
    document = json.loads(make_notebooks.notebook(page))
    assert document["nbformat"] == 4
    code = ["".join(cell["source"]) for cell in document["cells"] if cell["cell_type"] == "code"]
    text = (ROOT / "docs" / page).read_text()
    blocks = [block.strip("\n") for block in make_notebooks.BLOCK.findall(text)]
    assert code == blocks and code
    # Together the code cells are a program: the docs test runs the same blocks.
    compile("\n".join(code), page, "exec")
    first = "".join(document["cells"][0]["source"])
    assert first.startswith("# ") and "generated from" in first
