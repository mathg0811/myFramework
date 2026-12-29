from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tests.architecture._baseline import (
    BaselineSchemaError,
    evaluate_gate_violations,
    load_baseline,
)
from tests.architecture._registry import GATE_REGISTRY, REPO_ROOT, format_gate_failure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run standalone architecture fitness gates without pytest."
    )
    parser.add_argument(
        "repo_root",
        nargs="?",
        default=str(REPO_ROOT),
        help="Target repository root (default: current repository).",
    )
    parser.add_argument(
        "--strict-stale",
        action="store_true",
        help="Exit 1 if tests/architecture/baseline.json contains stale resolved entries.",
    )
    args = parser.parse_args(argv)
    target_root = Path(args.repo_root).resolve()

    valid_ids = frozenset(spec.gate_id for spec in GATE_REGISTRY)
    try:
        baseline = load_baseline(target_root, valid_gate_ids=valid_ids)
    except BaselineSchemaError as exc:
        print(f"[ARCHITECTURE BASELINE INVALID] {exc}", file=sys.stderr)
        return 1

    failures: list[str] = []
    stale_entries: list[str] = []
    for spec in GATE_REGISTRY:
        raw_violations = spec.check(target_root)
        evaluation = evaluate_gate_violations(spec.gate_id, raw_violations, baseline)
        if evaluation.unbaselined:
            failures.append(format_gate_failure(spec, evaluation.unbaselined))
        stale_entries.extend(evaluation.stale_entries)

    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1

    if stale_entries:
        print(
            f"[BASELINE PRUNE AVAILABLE] {len(stale_entries)} resolved/reduced entry(ies) "
            "can be tightened via `python -m tests.architecture.baseline --prune`:"
        )
        for item in stale_entries:
            print(f"  - {item}")
        if args.strict_stale:
            return 1

    print(f"[ARCHITECTURE GATES PASSED] {len(GATE_REGISTRY)} gates verified at {target_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
