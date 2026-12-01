"""End to end: YAML config → CLI → pipeline → JSON lines on Linux and Windows CI (M1 exit)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from visionarch.cli import EXIT_CONFIG, EXIT_ERROR, EXIT_OK, main
from visionarch.config.loader import load_config
from visionarch.core import DetectionsResult, result_from_dict

REPO = Path(__file__).resolve().parents[2]
CONFIGS = sorted(
    [*(REPO / "configs").glob("*.yaml"), *(REPO / "projects").glob("*/configs/*.yaml")]
)


def _write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _demo(tmp_path: Path, frames: int = 40) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(
        (REPO / "configs" / "demo_synthetic.yaml").read_text("utf-8")
    )
    data["source"]["num_frames"] = frames
    data["sinks"] = [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}]
    return data


def _records(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(args), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_example_configs_are_valid(path: Path) -> None:
    assert load_config(path).version == 1


def test_demo_config_end_to_end(tmp_path: Path) -> None:
    code, out, err = _cli("run", str(_write(tmp_path, _demo(tmp_path))))
    assert code == EXIT_OK, err
    records = _records(tmp_path)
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


def test_video_file_end_to_end(tmp_path: Path, make_video: Callable[..., str]) -> None:
    data = _demo(tmp_path)
    data["source"] = {"type": "video_file", "path": make_video("clip.avi", num_frames=12)}
    data["model"]["backend"].pop("options")
    code, _, err = _cli("run", str(_write(tmp_path, data)))
    assert code == EXIT_OK, err
    records = _records(tmp_path)
    assert [r["obs_id"] for r in records] == list(range(12))
    assert records[1]["t"] == {"t_ns": 40_000_000, "clock": "clip"}


def test_json_summary_and_limit(tmp_path: Path) -> None:
    code, out, _ = _cli(
        "run", str(_write(tmp_path, _demo(tmp_path))), "--max-observations", "5", "--json"
    )
    assert code == EXIT_OK
    summary = json.loads(out)
    assert summary["records"] == 5
    assert set(summary["stage_latency_s"]) == {"source", "predict", "guard", "sink"}


def test_configuration_errors_exit_2(tmp_path: Path) -> None:
    data = _demo(tmp_path)
    data["source"]["frames"] = 3
    code, _, err = _cli("run", str(_write(tmp_path, data)))
    assert code == EXIT_CONFIG
    assert "unknown option(s) ['frames']" in err
    code, _, err = _cli("run", str(tmp_path / "missing.yaml"))
    assert code == EXIT_CONFIG


def test_runtime_errors_exit_1(tmp_path: Path) -> None:
    data = _demo(tmp_path)
    data["model"]["backend"]["options"] = {"faults": {"raise_on_calls": [3]}}
    data["fallback"] = {"type": "default", "max_retries": 0, "on_exhausted": "abort"}
    code, _, err = _cli("run", str(_write(tmp_path, data)))
    assert code == EXIT_ERROR
    assert "InferenceError" in err


def test_no_command_prints_help() -> None:
    code, out, _ = _cli()
    assert code == EXIT_OK and "usage: visionarch" in out


def test_real_process(tmp_path: Path) -> None:
    config = _write(tmp_path, _demo(tmp_path, frames=8))
    done = subprocess.run(
        [sys.executable, "-m", "visionarch.cli", "run", str(config)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == EXIT_OK, done.stderr
    assert len(_records(tmp_path)) == 8


def test_pose_demo_end_to_end(tmp_path: Path) -> None:
    data: dict[str, Any] = yaml.safe_load(
        (REPO / "configs" / "demo_pose_synthetic.yaml").read_text("utf-8")
    )
    data["source"]["num_frames"] = 6
    data["sinks"] = [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}]
    code, out, err = _cli("run", str(_write(tmp_path, data)))
    assert code == EXIT_OK, err
    records = _records(tmp_path)
    assert set(records[0]["predictions"]) == {"detections", "pose"}
    assert records[0]["predictions"]["pose"]["skeleton"] == "coco17"
    assert any(v["output"] == "persons" for v in records[0]["verdicts"])  # person-guard verdicts
    assert "person_cap" in out
