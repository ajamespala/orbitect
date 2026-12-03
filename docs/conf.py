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
exclude_patterns = ["_build", "brief.md", "roadmap.md", "reference", "images", "notebooks"]

myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_preserve_defaults = True
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_numpy_docstring = True
napoleon_google_docstring = False

html_theme = "furo"
html_title = "Orbitect"
