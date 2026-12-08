"""Run the Python code blocks in the docs so examples cannot go stale."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
# Pages whose examples run longer than about 30 seconds in CI are marked slow.
PAGES = [
    "index.md",
    "orbits.md",
    pytest.param("families.md", marks=pytest.mark.slow),
    pytest.param("guide.md", marks=pytest.mark.slow),
    pytest.param("problems.md", marks=pytest.mark.slow),
    "earth.md",
    "transfers.md",
    pytest.param("escape.md", marks=pytest.mark.slow),
    "disposal.md",
    "stationkeeping.md",
    pytest.param("fidelity.md", marks=pytest.mark.slow),
    "benchmarks.md",
    pytest.param("learn.md", marks=pytest.mark.slow),
    pytest.param("viewer.md", marks=pytest.mark.slow),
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
