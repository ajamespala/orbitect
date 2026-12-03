"""Turn the worked examples in the docs into Jupyter notebooks.

Each docs page listed below becomes one notebook: its prose as text cells and
its Python blocks as code cells, in order. The page is the single source, and
its blocks are run by the test suite, so a notebook cannot drift from an
example that works. Run this after editing one of the pages:

    python tools/make_notebooks.py

A test compares the notebooks in ``docs/notebooks`` with what this would write.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
# Docs page -> notebook, one per mission design app or worked example.
NOTEBOOKS = {
    "earth.md": "circular_transfers.ipynb",
    "fidelity.md": "higher_fidelity.ipynb",
    "disposal.md": "disposal.ipynb",
    "problems.md": "bigger_problems.ipynb",
    "transfers.md": "orbit_transfers.ipynb",
    "stationkeeping.md": "station_keeping.ipynb",
}
# A `{code-block} python` block is an example too slow for the docs test: the
# page shows it unrun, and the notebook carries it like any other.
BLOCK = re.compile(r"```(?:python|\{code-block\} python)\n(.*?)```\n?", re.DOTALL)
SETUP = (
    "This notebook is generated from the project's documentation page "
    "`docs/{page}`; the page's examples are run by the test suite. "
    "To run it, install the package first: `pip install orbitect`, or "
    '`pip install -e ".[dev]"` from a checkout.'
)


def _cell(kind: str, text: str) -> dict:
    lines = text.strip("\n").splitlines(keepends=True)
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    cell: dict = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def notebook(page: str) -> str:
    """Return the notebook for one docs page, as JSON text."""
    text = (DOCS / page).read_text()
    cells = []
    position = 0
    for match in BLOCK.finditer(text):
        prose = text[position : match.start()]
        if prose.strip():
            cells.append(_cell("markdown", prose))
        cells.append(_cell("code", match.group(1)))
        position = match.end()
    if text[position:].strip():
        cells.append(_cell("markdown", text[position:]))
    # The title first, then how to run the notebook.
    title, _, rest = "".join(cells[0]["source"]).partition("\n")
    cells[0] = _cell("markdown", f"{title}\n\n{SETUP.format(page=page)}\n{rest}")
    document = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    """Write every notebook."""
    out = DOCS / "notebooks"
    out.mkdir(exist_ok=True)
    for page, name in NOTEBOOKS.items():
        (out / name).write_text(notebook(page))
        print(f"wrote docs/notebooks/{name} from docs/{page}")


if __name__ == "__main__":
    main()
