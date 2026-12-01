"""``visionarch-data``: command line of the data engine.

    visionarch-data ingest --manifest FILE --project NAME --tier A|B --source S --license L
                           --consent yes|no|not_required --prefix P [--license-notes T] FILES...
    visionarch-data verify --manifest FILE

Media paths must be under ``$VISIONARCH_DATA`` (DATA_POLICY §2). Exit codes: 0 success, 1 problems
found by ``verify``, 2 configuration or input error.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from visionarch.core.errors import ConfigError, ContractViolation
from visionarch.io.data_paths import DATA_ENV
from visionarch_data.ingest import Provenance, ingest, verify
from visionarch_data.manifest_io import load_manifest, save_manifest

EXIT_OK, EXIT_PROBLEMS, EXIT_CONFIG = 0, 1, 2


def build_parser() -> argparse.ArgumentParser:
    """Argument parser."""
    parser = argparse.ArgumentParser(prog="visionarch-data", description="visionarch data engine")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("ingest", help="register media files in a clip manifest")
    add.add_argument("--manifest", required=True, help="manifest YAML (created if missing)")
    add.add_argument("--project", required=True, help="project name, e.g. volleyball_pose")
    add.add_argument("--tier", required=True, choices=["A", "B"])
    add.add_argument("--source", required=True, help="URL, dataset name, or self-recorded")
    add.add_argument("--license", required=True, help="SPDX identifier or license name")
    add.add_argument("--license-notes", default="", help="attribution, academic-only terms, ...")
    add.add_argument("--consent", required=True, choices=["yes", "no", "not_required"])
    add.add_argument("--prefix", required=True, help="id prefix, e.g. volley-a")
    add.add_argument("files", nargs="+", type=Path, help="media files under $VISIONARCH_DATA")
    check = commands.add_parser(
        "verify", help="check that registered files exist and are unchanged"
    )
    check.add_argument("--manifest", required=True)
    return parser


def main(
    argv: Sequence[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    """Run the CLI and return an exit code."""
    out, err = out or sys.stdout, err or sys.stderr
    args = build_parser().parse_args(argv)
    try:
        root = _data_root()
        if args.command == "ingest":
            manifest = load_manifest(args.manifest, project=args.project)
            provenance = Provenance(
                tier=args.tier,
                source=args.source,
                license=args.license,
                license_notes=args.license_notes,
                consent=args.consent,
                id_prefix=args.prefix,
            )
            result = ingest(args.files, manifest, provenance, data_root=root)
            save_manifest(args.manifest, result.manifest)
            for entry in result.added:
                print(f"added      {entry.id}  {entry.path}", file=out)
            for entry in result.unchanged:
                print(f"registered {entry.id}  {entry.path}", file=out)
            return EXIT_OK
        problems = verify(load_manifest(args.manifest), data_root=root)
    except (ConfigError, ContractViolation) as exc:
        print(f"error: {exc}", file=err)
        return EXIT_CONFIG
    for problem in problems:
        print(problem, file=out)
    print(f"{len(problems)} problem(s)", file=out)
    return EXIT_PROBLEMS if problems else EXIT_OK


def _data_root() -> Path:
    root = os.environ.get(DATA_ENV)
    if not root:
        raise ConfigError(f"set {DATA_ENV} to the data root (docs/DATA_POLICY.md §2)")
    return Path(root)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
