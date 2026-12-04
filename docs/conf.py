"""Sphinx configuration for the Orbitect documentation."""

from orbitect import __version__

project = "Orbitect"
author = "James Pala"
copyright = "2026, James Pala"
release = __version__

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"

# Planning notes and the reference live in docs/ but are not part of the site.
exclude_patterns = [
    "_build",
    "_generated",
    "brief.md",
    "roadmap.md",
    "reference",
    "images",
    "notebooks",
    "data",
]

myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_preserve_defaults = True
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "furo"
html_title = "Orbitect"


def _publish_notebooks(app, exception):  # type: ignore[no-untyped-def]
    """Copy the worked-example notebooks into the built site, under notebooks/."""
    import shutil
    from pathlib import Path

    if exception is not None or app.builder.format != "html":
        return
    source = Path(app.srcdir) / "notebooks"
    target = Path(app.outdir) / "notebooks"
    target.mkdir(parents=True, exist_ok=True)
    for notebook in sorted(source.glob("*.ipynb")):
        shutil.copy2(notebook, target / notebook.name)


def _write_benchmark_board(app):  # type: ignore[no-untyped-def]
    """Turn the stored benchmark run into the table the benchmarks page includes."""
    from pathlib import Path

    from orbitect.benchmarks.board import board_markdown, load_board

    source = Path(app.srcdir)
    target = source / "_generated" / "benchmark_board.md"
    target.parent.mkdir(exist_ok=True)
    text = board_markdown(load_board(source / "data" / "benchmarks.json"))
    if not target.exists() or target.read_text() != text:
        target.write_text(text)


def setup(app):  # type: ignore[no-untyped-def]
    """Write the benchmark board before reading, and publish the notebooks after."""
    app.connect("builder-inited", _write_benchmark_board)
    app.connect("build-finished", _publish_notebooks)
    return {"parallel_read_safe": True}
