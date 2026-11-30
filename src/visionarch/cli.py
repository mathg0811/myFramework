"""Command-line entry point (the ``apps`` layer, top of the dependency graph).

Only ``--version`` exists for now; ``visionarch run <config>`` arrives with the pipeline in M1.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from visionarch import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="visionarch",
        description="Model-agnostic, low-latency edge vision inference framework.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
