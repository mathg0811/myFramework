"""Helpers to run the assembled CLI in integration and SIL tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import yaml

from visionarch.apps.cli import main

REPO = Path(__file__).resolve().parents[1]


def write_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def demo_config(tmp_path: Path, frames: int = 40) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(
        (REPO / "configs" / "demo_synthetic.yaml").read_text("utf-8")
    )
    data["source"]["num_frames"] = frames
    data["sinks"] = [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}]
    return data


def read_records(tmp_path: Path) -> list[dict[str, Any]]:
    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def run_cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(args), out=out, err=err)
    return code, out.getvalue(), err.getvalue()
