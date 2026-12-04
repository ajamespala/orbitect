"""Run the Python code blocks in the docs so examples cannot go stale."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = [
    "index.md",
    "orbits.md",
    "families.md",
    "guide.md",
    "problems.md",
    "earth.md",
    "transfers.md",
    "escape.md",
    "disposal.md",
    "stationkeeping.md",
    "fidelity.md",
    "benchmarks.md",
    "viewer.md",
    "../README.md",
]
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


@pytest.mark.parametrize("page", PAGES)
def test_python_blocks_run(page: str) -> None:
    blocks = BLOCK.findall((DOCS / page).read_text())
    assert blocks, f"no python blocks in {page}"
    # Blocks on one page build on each other, as a reader would run them in order.
    namespace: dict = {}
    for code in blocks:
        exec(compile(code, f"{page}", "exec"), namespace)
