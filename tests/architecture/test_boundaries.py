from __future__ import annotations

import pytest

from tests.architecture._baseline import evaluate_gate_violations, load_baseline
from tests.architecture._registry import (
    GATE_REGISTRY,
    REPO_ROOT,
    GateSpec,
    format_gate_failure,
)

_VALID_GATE_IDS = frozenset(spec.gate_id for spec in GATE_REGISTRY)


def test_architecture_baseline_schema_valid() -> None:
    load_baseline(REPO_ROOT, valid_gate_ids=_VALID_GATE_IDS)


@pytest.mark.parametrize("spec", GATE_REGISTRY, ids=lambda s: s.gate_id)
def test_architecture_gate(spec: GateSpec) -> None:
    baseline = load_baseline(REPO_ROOT, valid_gate_ids=_VALID_GATE_IDS)
    raw_violations = spec.check(REPO_ROOT)
    evaluation = evaluate_gate_violations(spec.gate_id, raw_violations, baseline)
    assert not evaluation.unbaselined, format_gate_failure(spec, evaluation.unbaselined)
