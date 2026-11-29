"""The web front end: a small API that runs solves and a 3D viewer that shows them.

Two ways to use it:

* ``orbitect-web`` serves the viewer and a live solve API on this machine. It needs
  the ``web`` extra: ``pip install "orbitect[web]"``.
* ``python -m orbitect.apps.web.demo DIR`` writes the viewer as a static site with
  precomputed results, for hosting anywhere that serves files.
"""

from pathlib import Path

__all__ = ["STATIC_DIR"]

STATIC_DIR = Path(__file__).parent / "static"
"""Where the viewer's files live."""
