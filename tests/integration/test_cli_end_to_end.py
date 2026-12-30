"""CLI with a real source, config errors, and runtime errors (demos: ``tests/system/sil``)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.cli_helpers import REPO, demo_config, read_records, run_cli, write_config

from visionarch.apps.cli import EXIT_CONFIG, EXIT_ERROR, EXIT_OK
from visionarch.apps.config.loader import load_config

pytestmark = pytest.mark.integration

CONFIGS = sorted(
    [
        *(REPO / "configs").glob("*.yaml"),
        *(REPO / "projects/volleyball_pose/configs").glob("*.yaml"),
    ]
)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_example_configs_are_valid(path: Path) -> None:
    assert load_config(path).version == 1


def test_video_file_end_to_end(tmp_path: Path, make_video: Callable[..., str]) -> None:
    data = demo_config(tmp_path)
    data["source"] = {"type": "video_file", "path": make_video("clip.avi", num_frames=12)}
    data["model"]["backend"].pop("options")
    code, _, err = run_cli("run", str(write_config(tmp_path, data)))
    assert code == EXIT_OK, err
    records = read_records(tmp_path)
    assert [r["obs_id"] for r in records] == list(range(12))
    assert records[1]["t"] == {"t_ns": 40_000_000, "clock": "clip"}


def test_json_summary_and_limit(tmp_path: Path) -> None:
    code, out, _ = run_cli(
        "run",
        str(write_config(tmp_path, demo_config(tmp_path))),
        "--max-observations",
        "5",
        "--json",
    )
    assert code == EXIT_OK
    summary = json.loads(out)
    assert summary["records"] == 5
    assert set(summary["stage_latency_s"]) == {"source", "predict", "guard", "sink"}


def test_configuration_errors_exit_2(tmp_path: Path) -> None:
    data = demo_config(tmp_path)
    data["source"]["frames"] = 3
    code, _, err = run_cli("run", str(write_config(tmp_path, data)))
    assert code == EXIT_CONFIG
    assert "unknown option(s) ['frames']" in err
    code, _, err = run_cli("run", str(tmp_path / "missing.yaml"))
    assert code == EXIT_CONFIG


def test_runtime_errors_exit_1(tmp_path: Path) -> None:
    data = demo_config(tmp_path)
    data["model"]["backend"]["options"] = {"faults": {"raise_on_calls": [3]}}
    data["fallback"] = {"type": "default", "max_retries": 0, "on_exhausted": "abort"}
    code, _, err = run_cli("run", str(write_config(tmp_path, data)))
    assert code == EXIT_ERROR
    assert "InferenceError" in err


def test_no_command_prints_help() -> None:
    code, out, _ = run_cli()
    assert code == EXIT_OK and "usage: visionarch" in out
