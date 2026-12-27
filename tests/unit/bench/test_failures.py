from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml

from visionarch.apps.bench.failures import (
    SCENARIOS,
    FailureOptions,
    failure_report,
    random_track,
    render_failure_report,
    run_failure_suite,
)
from visionarch.apps.cli import EXIT_CONFIG, EXIT_OK, main
from visionarch.modules.guardrails.rules.pose import CropOverlap, KeypointConfidence
from visionarch.modules.guardrails.rules.pose_temporal import (
    BoneLengthConsistency,
    LeftRightSwap,
    TemporalSmoothness,
)
from visionarch.shared.core import ConfigError, Guardrail

pytestmark = pytest.mark.unit

SMALL = FailureOptions(trials=20, frames=8, seed=1)


def test_suite_detects_every_scenario_with_the_full_rule_set() -> None:
    guards: list[Guardrail] = [
        KeypointConfidence(),
        CropOverlap(),
        LeftRightSwap(),
        TemporalSmoothness(),
        BoneLengthConsistency(),
    ]
    body = run_failure_suite(guards, SMALL)
    rates = {s["id"]: s["detection_rate"] for s in body["scenarios"]}
    assert set(rates) == {s.id for s in SCENARIOS}
    assert min(rates.values()) >= 0.8
    assert body["false_alarms"]["frames"] == 20 * 8
    assert body["false_alarms"]["rate"] < 0.15
    assert body["guard_latency_s"]["p95"] > 0
    again = run_failure_suite(guards, SMALL)
    assert {k: v for k, v in again.items() if k != "guard_latency_s"} == {
        k: v for k, v in body.items() if k != "guard_latency_s"
    }  # deterministic apart from timing


def test_a_rule_set_without_temporal_rules_misses_swaps() -> None:
    body = run_failure_suite([KeypointConfidence()], SMALL)
    assert all(s["detection_rate"] == 0 for s in body["scenarios"])
    assert body["false_alarms"]["rate"] == 0


def test_tracks_and_options() -> None:
    import numpy as np

    track = random_track(np.random.default_rng(0), SMALL)
    assert len(track) == 8 and 1 <= len(track[0]) <= 3
    with pytest.raises(ConfigError):
        FailureOptions(frames=2)


def _config(tmp_path: Path, guardrails: list[dict[str, object]]) -> Path:
    data = {
        "source": {"type": "synthetic"},
        "model": {"type": "never-built"},  # the failure suite loads guardrails only
        "guardrails": guardrails,
        "sinks": [{"type": "jsonl", "path": str(tmp_path / "x.jsonl")}],
    }
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_report_and_cli(tmp_path: Path) -> None:
    config = _config(tmp_path, [{"type": "lr_swap_check"}, {"type": "temporal_smoothness"}])
    report = failure_report(config, SMALL)
    assert report["kind"] == "visionarch.failure_report" and report["schema_version"] == 1
    text = render_failure_report(report)
    assert "| left_right_swap | FM-PE-06 |" in text and "False alarms" in text
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "bench",
            "failures",
            str(config),
            "--trials",
            "5",
            "--frames",
            "6",
            "--out",
            str(tmp_path),
        ],
        out=out,
        err=err,
    )
    assert code == EXIT_OK, err.getvalue()
    saved = json.loads((tmp_path / "failures-p.json").read_text(encoding="utf-8"))
    assert saved["options"]["trials"] == 5 and (tmp_path / "failures-p.md").is_file()
    empty = _config(tmp_path, [])
    with pytest.raises(ConfigError, match="no guardrails"):
        failure_report(empty, SMALL)
    assert main(["bench", "failures", str(empty)], out=out, err=err) == EXIT_CONFIG
