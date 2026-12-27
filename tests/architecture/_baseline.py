from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tests.architecture._checks import MAX_SRC_FILE_LINES

BASELINE_REL_PATH = Path("tests") / "architecture" / "baseline.json"
SUPPORTED_BASELINE_SCHEMA_VERSION = 1
NON_BASELINABLE_GATES = frozenset(
    {
        "SRC_LAYOUT_ALLOWLIST",
        "TEST_INTEGRITY",
        "NO_SHADOW_TOOL_CONFIGS",
        "NO_UTF8_BOM",
    }
)

_ALLOWED_TOP_LEVEL_KEYS = frozenset({"schema_version", "gates", "max_lines"})
_PATH_LINENO_RE = re.compile(r"^([^:]+):\d+:(.+)$")
_LINE_BUDGET_RE = re.compile(r"^(.+?): (\d+) lines \(limit: (\d+)\)$")
_CONSECUTIVE_SPLIT_RE = re.compile(
    r"^consecutive numbered split files for '([^']+)': \['([^']+)'"
)


class BaselineSchemaError(ValueError):
    """Raised when tests/architecture/baseline.json is malformed or violates anti-abuse rules."""


@dataclass(frozen=True, slots=True)
class ArchitectureBaseline:
    """Validated legacy violation freeze table (monotonic ratchet)."""

    gates: dict[str, dict[str, int]]
    max_lines: dict[str, int]

    @property
    def is_empty(self) -> bool:
        return not self.gates and not self.max_lines


@dataclass(frozen=True, slots=True)
class GateEvaluation:
    """Result of evaluating a single gate's raw violations against a baseline."""

    unbaselined: list[str]
    stale_entries: list[str]


def empty_baseline() -> ArchitectureBaseline:
    return ArchitectureBaseline(gates={}, max_lines={})


def normalize_violation_fingerprint(raw: str) -> str:
    """Normalize OS path separators and strip line numbers for stable fingerprinting."""
    posix_text = raw.replace("\\", "/")
    split_match = _CONSECUTIVE_SPLIT_RE.match(posix_text)
    if split_match:
        prefix = split_match.group(1)
        parent = PurePosixPath(split_match.group(2)).parent.as_posix()
        return f"consecutive numbered split files for '{prefix}' in '{parent}'"
    match = _PATH_LINENO_RE.match(posix_text)
    if match:
        return f"{match.group(1)}:{match.group(2)}"
    return posix_text


def parse_line_budget_violation(raw: str) -> tuple[str, int, int] | None:
    """Parse '<path>: <N> lines (limit: <M>)' violations into (posix_path, actual, limit)."""
    posix_text = raw.replace("\\", "/")
    match = _LINE_BUDGET_RE.match(posix_text)
    if not match:
        return None
    return match.group(1), int(match.group(2)), int(match.group(3))


def _validate_positive_int(raw: object, *, label: str, min_value: int = 1) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < min_value:
        raise BaselineSchemaError(f"{label} must be an integer >= {min_value}, got {raw!r}")
    return raw


def _validate_gates_section(
    raw_gates: object,
    valid_gate_ids: frozenset[str],
) -> dict[str, dict[str, int]]:
    if not isinstance(raw_gates, dict):
        raise BaselineSchemaError("'gates' must be a JSON object")
    parsed: dict[str, dict[str, int]] = {}
    for gate_id, entries in raw_gates.items():
        if not isinstance(gate_id, str) or gate_id not in valid_gate_ids:
            raise BaselineSchemaError(f"unknown gate_id in baseline: {gate_id!r}")
        if gate_id in NON_BASELINABLE_GATES:
            raise BaselineSchemaError(
                f"gate '{gate_id}' is non-baselinable and cannot appear in baseline.json"
            )
        if not isinstance(entries, dict):
            raise BaselineSchemaError(f"gates['{gate_id}'] must be a JSON object")
        gate_counts: dict[str, int] = {}
        for fp, count in entries.items():
            if not isinstance(fp, str) or not fp.strip():
                raise BaselineSchemaError(f"gates['{gate_id}'] contains invalid fingerprint {fp!r}")
            if "\\" in fp:
                raise BaselineSchemaError(
                    f"gates['{gate_id}'] fingerprint must use POSIX '/' paths: {fp!r}"
                )
            gate_counts[fp] = _validate_positive_int(
                count, label=f"gates['{gate_id}'][{fp!r}]", min_value=1
            )
        if gate_counts:
            parsed[gate_id] = gate_counts
    return parsed


def _validate_max_lines_section(raw_max_lines: object) -> dict[str, int]:
    if not isinstance(raw_max_lines, dict):
        raise BaselineSchemaError("'max_lines' must be a JSON object")
    parsed: dict[str, int] = {}
    for rel_path, ceiling in raw_max_lines.items():
        if (
            not isinstance(rel_path, str)
            or not rel_path.strip()
            or "\\" in rel_path
            or rel_path.startswith(("./", "/"))
            or ".." in Path(rel_path).parts
        ):
            raise BaselineSchemaError(
                f"max_lines key must be a clean repo-relative POSIX path, got {rel_path!r}"
            )
        parsed[rel_path] = _validate_positive_int(
            ceiling,
            label=f"max_lines[{rel_path!r}]",
            min_value=MAX_SRC_FILE_LINES + 1,
        )
    return parsed


def load_baseline(
    repo_root: Path,
    *,
    valid_gate_ids: frozenset[str],
) -> ArchitectureBaseline:
    """Load and Fail-Fast validate optional tests/architecture/baseline.json."""
    baseline_path = repo_root / BASELINE_REL_PATH
    if not baseline_path.exists():
        return empty_baseline()

    try:
        raw_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineSchemaError(f"failed to read {BASELINE_REL_PATH}: {exc}") from exc

    if not isinstance(raw_data, dict):
        raise BaselineSchemaError(f"{BASELINE_REL_PATH} root must be a JSON object")

    unknown_keys = sorted(set(raw_data) - _ALLOWED_TOP_LEVEL_KEYS)
    if unknown_keys:
        raise BaselineSchemaError(f"unknown key(s) in {BASELINE_REL_PATH}: {unknown_keys}")

    version = raw_data.get("schema_version")
    if isinstance(version, bool) or version != SUPPORTED_BASELINE_SCHEMA_VERSION:
        raise BaselineSchemaError(
            f"unsupported baseline schema_version={version!r} "
            f"(expected {SUPPORTED_BASELINE_SCHEMA_VERSION})"
        )

    gates = _validate_gates_section(raw_data.get("gates", {}), valid_gate_ids)
    max_lines = _validate_max_lines_section(raw_data.get("max_lines", {}))
    return ArchitectureBaseline(gates=gates, max_lines=max_lines)


def _evaluate_bloat_line_budgets(
    raw_violations: list[str],
    baseline_max_lines: dict[str, int],
) -> tuple[list[str], list[str], list[str]]:
    other_violations: list[str] = []
    unbaselined_line: list[str] = []
    stale_line: list[str] = []
    seen_paths: set[str] = set()

    for raw in raw_violations:
        parsed = parse_line_budget_violation(raw)
        if parsed is None:
            other_violations.append(raw)
            continue
        rel_path, actual_lines, limit = parsed
        seen_paths.add(rel_path)
        allowed_max = baseline_max_lines.get(rel_path)
        if allowed_max is None:
            unbaselined_line.append(raw)
        elif actual_lines > allowed_max:
            unbaselined_line.append(
                f"{rel_path}: {actual_lines} lines exceeds baselined max_lines "
                f"{allowed_max} (limit: {limit})"
            )
        elif actual_lines < allowed_max:
            stale_line.append(
                f"max_lines:{rel_path} (actual {actual_lines} < baseline {allowed_max})"
            )

    for rel_path in sorted(baseline_max_lines):
        if rel_path not in seen_paths:
            stale_line.append(
                f"max_lines:{rel_path} (resolved <= {MAX_SRC_FILE_LINES} lines)"
            )
    return other_violations, unbaselined_line, stale_line


def evaluate_gate_violations(
    gate_id: str,
    raw_violations: list[str],
    baseline: ArchitectureBaseline,
) -> GateEvaluation:
    """Compare raw gate violations against the baseline ratchet."""
    if gate_id in NON_BASELINABLE_GATES:
        return GateEvaluation(unbaselined=list(raw_violations), stale_entries=[])

    unbaselined: list[str] = []
    stale: list[str] = []
    remaining = raw_violations

    if gate_id == "BLOAT_AND_SPLIT_NAME_BRAKE":
        remaining, unbaselined_line, stale_line = _evaluate_bloat_line_budgets(
            raw_violations, baseline.max_lines
        )
        unbaselined.extend(unbaselined_line)
        stale.extend(stale_line)

    allowed_counts = baseline.gates.get(gate_id, {})
    seen_counts: Counter[str] = Counter()
    for raw in remaining:
        fp = normalize_violation_fingerprint(raw)
        seen_counts[fp] += 1
        if seen_counts[fp] > allowed_counts.get(fp, 0):
            unbaselined.append(raw)

    for fp in sorted(allowed_counts):
        actual = seen_counts.get(fp, 0)
        allowed = allowed_counts[fp]
        if actual < allowed:
            stale.append(f"{gate_id}:{fp} (actual {actual} < baseline {allowed})")

    return GateEvaluation(unbaselined=unbaselined, stale_entries=stale)


def build_snapshot_baseline(
    gate_violations: dict[str, list[str]],
) -> ArchitectureBaseline:
    """Build a fresh baseline snapshot from current baselinable violations (Phase R0)."""
    gates: dict[str, dict[str, int]] = {}
    max_lines: dict[str, int] = {}

    for gate_id, raw_list in sorted(gate_violations.items()):
        if gate_id in NON_BASELINABLE_GATES:
            continue
        counts: Counter[str] = Counter()
        for raw in raw_list:
            if gate_id == "BLOAT_AND_SPLIT_NAME_BRAKE":
                parsed = parse_line_budget_violation(raw)
                if parsed is not None:
                    rel_path, actual_lines, _ = parsed
                    max_lines[rel_path] = max(max_lines.get(rel_path, 0), actual_lines)
                    continue
            counts[normalize_violation_fingerprint(raw)] += 1
        if counts:
            gates[gate_id] = dict(sorted(counts.items()))

    return ArchitectureBaseline(gates=gates, max_lines=dict(sorted(max_lines.items())))


def prune_baseline(
    current: ArchitectureBaseline,
    gate_violations: dict[str, list[str]],
) -> ArchitectureBaseline:
    """Monotonically tighten an existing baseline (never adds or increases limits)."""
    actual_snapshot = build_snapshot_baseline(gate_violations)

    tightened_gates: dict[str, dict[str, int]] = {}
    for gate_id, allowed_map in sorted(current.gates.items()):
        actual_map = actual_snapshot.gates.get(gate_id, {})
        kept: dict[str, int] = {}
        for fp, allowed_count in sorted(allowed_map.items()):
            new_count = min(allowed_count, actual_map.get(fp, 0))
            if new_count > 0:
                kept[fp] = new_count
        if kept:
            tightened_gates[gate_id] = kept

    tightened_max_lines: dict[str, int] = {}
    for rel_path, allowed_max in sorted(current.max_lines.items()):
        actual_lines = actual_snapshot.max_lines.get(rel_path)
        if actual_lines is not None:
            tightened_max_lines[rel_path] = min(allowed_max, actual_lines)

    return ArchitectureBaseline(gates=tightened_gates, max_lines=tightened_max_lines)


def serialize_baseline(baseline: ArchitectureBaseline) -> str:
    payload = {
        "schema_version": SUPPORTED_BASELINE_SCHEMA_VERSION,
        "gates": {g: dict(sorted(m.items())) for g, m in sorted(baseline.gates.items())},
        "max_lines": dict(sorted(baseline.max_lines.items())),
    }
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"
