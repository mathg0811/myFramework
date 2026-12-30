"""Judges a stored closed-loop run against the simulated truth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from shapes_demo.reach import METRES_PER_PX, ReachSim
from shapes_demo.scenes import FPS


def main() -> None:
    """Replays the target; the commands come from the stored records."""
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    options = parser.parse_args()
    rows = [json.loads(line) for line in options.records.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in rows if "seq" in row]
    here, path, errors = ReachSim(1).position(), [], []
    levels: dict[str, int] = {}
    for row in rows:
        action = row["action"]
        command = action["command"] if action else None
        if command is not None:
            here = np.array(command["values"]["data"][-1])
        for verdict in action["verdicts"] if action else ():
            key = f"{verdict['level']}: {verdict['target']}"
            levels[key] = levels.get(key, 0) + 1
        path.append(here)
        goal = np.array(ReachSim.target.centre(row["seq"] + 1)) * METRES_PER_PX
        errors.append(float(np.linalg.norm(goal - here)))
    speed = np.abs(np.diff(np.array(path), axis=0)) * FPS
    no_command = [r["seq"] for r in rows if not r["action"] or r["action"]["command"] is None]
    settled = np.array([e for e, r in zip(errors, rows, strict=True) if r["seq"] >= 50])
    result = {
        "steps": len(rows),
        "steps_without_command": no_command,
        "error_mm_median_after_2s": round(float(np.median(settled)) * 1e3, 2),
        "error_mm_p95_after_2s": round(float(np.percentile(settled, 95)) * 1e3, 2),
        "largest_speed_m_per_s": round(float(speed.max()), 4),
        "lowest_position_m": np.min(path, axis=0).round(3).tolist(),
        "highest_position_m": np.max(path, axis=0).round(3).tolist(),
        "shield": levels,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
