"""The assembled application on the shipped demo configs with fake models (no files, no GPU)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from tests.cli_helpers import REPO, demo_config, read_records, run_cli, write_config

from visionarch.apps.cli import EXIT_OK
from visionarch.shared.core import DetectionsResult, result_from_dict

pytestmark = pytest.mark.sil


def test_demo_config_end_to_end(tmp_path: Path) -> None:
    code, out, err = run_cli("run", str(write_config(tmp_path, demo_config(tmp_path))))
    assert code == EXIT_OK, err
    records = read_records(tmp_path)
    assert [r["obs_id"] for r in records] == list(range(40))
    # call 30 returns NaN (injected): the fallback empties that prediction and says so
    failed = records[29]
    assert failed["predictions"] == {}
    assert failed["verdicts"][0]["rule_id"] == "fallback"
    assert failed["verdicts"][0]["level"] == "rejected"
    # every other record holds guarded detections that round-trip through the result registry
    kept = result_from_dict(records[0]["predictions"]["detections"])
    assert isinstance(kept, DetectionsResult)
    assert kept.scores.size == 0 or kept.scores.min() >= 0.5
    assert "fallbacks     emit_empty 1" in out
    assert "observations  40   records 40" in out


def test_real_process(tmp_path: Path) -> None:
    config = write_config(tmp_path, demo_config(tmp_path, frames=8))
    done = subprocess.run(
        [sys.executable, "-m", "visionarch.apps.cli", "run", str(config)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == EXIT_OK, done.stderr
    assert len(read_records(tmp_path)) == 8


def test_pose_demo_end_to_end(tmp_path: Path) -> None:
    data: dict[str, Any] = yaml.safe_load(
        (REPO / "configs" / "demo_pose_synthetic.yaml").read_text("utf-8")
    )
    data["source"]["num_frames"] = 6
    data["sinks"] = [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}]
    code, out, err = run_cli("run", str(write_config(tmp_path, data)))
    assert code == EXIT_OK, err
    records = read_records(tmp_path)
    assert set(records[0]["predictions"]) == {"detections", "pose"}
    assert records[0]["predictions"]["pose"]["skeleton"] == "coco17"
    assert any(v["output"] == "persons" for v in records[0]["verdicts"])  # person-guard verdicts
    assert "person_cap" in out
