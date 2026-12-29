from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tests.architecture._baseline import (
    BASELINE_REL_PATH,
    NON_BASELINABLE_GATES,
    BaselineSchemaError,
    build_snapshot_baseline,
    load_baseline,
    prune_baseline,
    serialize_baseline,
)
from tests.architecture._registry import GATE_REGISTRY, REPO_ROOT


def _collect_all_violations(repo_root: Path) -> dict[str, list[str]]:
    return {spec.gate_id: spec.check(repo_root) for spec in GATE_REGISTRY}


def _cmd_generate(repo_root: Path) -> int:
    baseline_path = repo_root / BASELINE_REL_PATH
    if baseline_path.exists():
        print(
            f"[BASELINE GENERATE REFUSED] {BASELINE_REL_PATH} already exists. "
            "Use --prune to tighten debt, or delete it first with human approval.",
            file=sys.stderr,
        )
        return 1

    violations_by_gate = _collect_all_violations(repo_root)
    blocked = [
        f"{gate_id}: {len(items)} violation(s)"
        for gate_id, items in violations_by_gate.items()
        if gate_id in NON_BASELINABLE_GATES and items
    ]
    if blocked:
        print(
            "[BASELINE GENERATE REFUSED] Fix non-baselinable gates first: "
            + ", ".join(blocked),
            file=sys.stderr,
        )
        return 1

    snapshot = build_snapshot_baseline(violations_by_gate)
    baseline_path = repo_root / BASELINE_REL_PATH
    if snapshot.is_empty:
        if baseline_path.exists():
            baseline_path.unlink()
        print("[BASELINE] Zero baselinable violations found; no baseline.json needed.")
        return 0

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(serialize_baseline(snapshot), encoding="utf-8")
    gate_entries = sum(len(m) for m in snapshot.gates.values())
    print(
        f"[BASELINE GENERATED] Wrote {BASELINE_REL_PATH} "
        f"({gate_entries} gate fingerprint(s), {len(snapshot.max_lines)} max_lines ceiling(s)). "
        "Submit via PR for human approval."
    )
    return 0


def _cmd_prune(repo_root: Path) -> int:
    baseline_path = repo_root / BASELINE_REL_PATH
    if not baseline_path.exists():
        print("[BASELINE] No baseline.json present; nothing to prune.")
        return 0

    valid_ids = frozenset(spec.gate_id for spec in GATE_REGISTRY)
    try:
        current = load_baseline(repo_root, valid_gate_ids=valid_ids)
    except BaselineSchemaError as exc:
        print(f"[BASELINE INVALID] {exc}", file=sys.stderr)
        return 1

    violations_by_gate = _collect_all_violations(repo_root)
    tightened = prune_baseline(current, violations_by_gate)
    if tightened.is_empty:
        baseline_path.unlink()
        print(
            f"[BASELINE PRUNED] All legacy violations resolved; removed {BASELINE_REL_PATH}."
        )
        return 0

    baseline_path.write_text(serialize_baseline(tightened), encoding="utf-8")
    gate_entries = sum(len(m) for m in tightened.gates.values())
    print(
        f"[BASELINE PRUNED] Tightened {BASELINE_REL_PATH} "
        f"({gate_entries} gate fingerprint(s), {len(tightened.max_lines)} max_lines ceiling(s))."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate (Phase R0) or monotonically prune tests/architecture/baseline.json."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate",
        action="store_true",
        help="Snapshot current legacy violations into tests/architecture/baseline.json (Phase R0).",
    )
    group.add_argument(
        "--prune",
        action="store_true",
        help="Monotonically tighten or remove resolved entries in baseline.json.",
    )
    parser.add_argument(
        "repo_root",
        nargs="?",
        default=str(REPO_ROOT),
        help="Target repository root (default: current repository).",
    )
    args = parser.parse_args(argv)
    target_root = Path(args.repo_root).resolve()

    if args.generate:
        return _cmd_generate(target_root)
    return _cmd_prune(target_root)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
