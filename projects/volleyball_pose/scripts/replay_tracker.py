"""Replay ``iou_tracker`` over recorded poses and report identity stability (#85).

Usage:
    uv run python projects/volleyball_pose/scripts/replay_tracker.py RUN.jsonl [--fps 60]
        [--setting iou,max_age_s,velocity_smoothing,new_track_score ...]

RUN.jsonl is the JSON-lines output of a pipeline run with a ``pose`` output (e.g.
``configs/track_pose_cuda.yaml``). Without ground-truth identities, stability is read from proxies:
ids started, median track lifetime, the share of person-frames inside tracks of at least 5 s, and
the share of boxes left untracked.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from visionarch.apps.testing import image_observation
from visionarch.modules.analysis.tracking import IoUTracker
from visionarch.shared.core import AnalysisInput, KeypointsResult, result_from_dict

DEFAULT_SETTINGS = ("0.2,0.5,0.5,0", "0.1,2.0,0.1,0", "0.1,2.0,0.1,0.6")


def replay(
    poses: Sequence[tuple[int, KeypointsResult]], fps: float, setting: str
) -> dict[str, float]:
    """Run the tracker with ``setting`` over ``poses`` and return the stability proxies."""
    iou, age, alpha, start = (float(v) for v in setting.split(","))
    tracker = IoUTracker(
        input="pose",
        input_kind="keypoints",
        iou_threshold=iou,
        max_age_s=age,
        velocity_smoothing=alpha,
        new_track_score=start,
    )
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    frames: dict[int, int] = defaultdict(int)
    untracked = total = 0
    for obs_id, pose in poses:
        observation = image_observation(obs_id, fps=fps, height=2, width=2)
        tracks = tracker.update(AnalysisInput(observation=observation, predictions={"pose": pose}))
        ids = tracks["tracks"].track_ids  # type: ignore[attr-defined]
        total += len(ids)
        untracked += int((ids < 0).sum())
        for tid in ids[ids >= 0].tolist():
            first.setdefault(tid, obs_id)
            last[tid] = obs_id
            frames[tid] += 1
    lifetime = np.array([(last[k] - first[k]) / fps for k in first])
    count = np.array([frames[k] for k in first])
    return {
        "ids": len(first),
        "median_lifetime_s": float(np.median(lifetime)),
        "frames_in_5s_tracks": float(count[lifetime >= 5].sum() / max(count.sum(), 1)),
        "untracked": untracked / max(total, 1),
    }


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="JSON-lines output with a 'pose' output")
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--setting", nargs="*", default=list(DEFAULT_SETTINGS))
    args = parser.parse_args()
    poses = []
    with Path(args.run).open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            pose = result_from_dict(record["predictions"]["pose"])
            assert isinstance(pose, KeypointsResult)
            poses.append((int(record["obs_id"]), pose))
    print(
        "| iou, max_age_s, smoothing, new_track_score | ids | median lifetime"
        " | in >= 5 s tracks | untracked |"
    )
    print("|---|---:|---:|---:|---:|")
    for setting in args.setting:
        r = replay(poses, args.fps, setting)
        print(
            f"| {setting} | {r['ids']} | {r['median_lifetime_s']:.2f} s | "
            f"{r['frames_in_5s_tracks']:.1%} | {r['untracked']:.1%} |"
        )


if __name__ == "__main__":
    main()
