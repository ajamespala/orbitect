"""The ``orbitect-web`` command: serve the viewer and the API on this machine."""

from __future__ import annotations

import argparse
import sys

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Run the web front end until interrupted.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. Defaults to the process's own.

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="orbitect-web",
        description="Serve the Orbitect viewer and its solve API on this machine.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000, help="port to listen on")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=180.0,
        metavar="SECONDS",
        help="longest one solve may run (default: 180)",
    )
    args = parser.parse_args(argv)
    try:
        import uvicorn

        from orbitect.apps.web.server import create_app
    except ImportError as missing:
        print(
            f"The web front end needs extra packages ({missing.name} is missing). "
            'Install them with: pip install "orbitect[web]"',
            file=sys.stderr,
        )
        return 1
    print(f"Orbitect is at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    uvicorn.run(
        create_app(time_limit_s=args.time_limit),
        host=args.host,
        port=args.port,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
