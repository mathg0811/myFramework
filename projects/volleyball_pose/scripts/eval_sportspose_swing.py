"""Validate ``arm_swing`` (F3 hand reach, F4 peak wrist speed) on SportsPose serves (#104, tier B).

Usage:
    uv run python projects/volleyball_pose/scripts/eval_sportspose_swing.py
        [--root $VISIONARCH_DATA/volleyball/SportsPose] [--cache outputs/sportspose_rtmpose]
        [--motions volley] [--out results.json]

SportsPose ``volley`` sequences are standing overhand serves. For every sequence and camera:

1. **Ground truth from 3D** (world z up, metres), with the analyzer's definitions: wrist speed over
   two frames (22 ms at 90 fps), a swing = wrist faster than 3 m/s with the wrist above its
   shoulder at some point; F4 = its peak speed, F3 = the highest hand (wrist + 0.37 forearm) while
   fast. Also the *visible* peak speed: the 3D velocity without its component along the camera's
   horizontal line of sight to the player, which is all one view can measure.
2. **Input**: the exact projection (undistorted) and the cached RTMPose-m keypoints of
   ``eval_sportspose_rtmpose.py`` (undistorted with the camera's lens model).
3. ``arm_swing`` with the session's calibrated camera; its fastest swing is compared with 3D.

SportsPose is licensed for academic use only (cite Ingwersen et al., CVSports 2023). Only aggregate
metrics may be published.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sportspose_flights import _PIXEL, load_pickle, project, undistort, world_camera

from visionarch.modules.analysis.swing import ArmSwing
from visionarch.shared.core import AnalysisInput, Event, KeypointsResult, TracksResult
from visionarch.shared.core.observation import Observation
from visionarch.shared.core.types import Timestamp
from visionarch.shared.ops.geometry import Camera

MIN_SPEED = 3.0
SPAN_S = 0.05  # --speed-span-s overrides; the 3D speed uses the same span
HAND_EXTENSION = 0.37
SIDES = ((5, 7, 9), (6, 8, 10))  # shoulder, elbow, wrist: left, right


def _frames(t: NDArray[np.float64]) -> int:
    """Frames spanned by a speed measurement (at least ``SPAN_S``, at least one)."""
    return max(1, int(np.ceil(SPAN_S / float(np.median(np.diff(t))) - 1e-9)))


def gt_swing(joints_up: NDArray[np.float64], t: NDArray[np.float64]) -> dict[str, float] | None:
    """The fastest overhand swing in 3D: peak speed, its time, hand reach, wrist position."""
    best: dict[str, float] | None = None
    for shoulder, elbow, wrist in SIDES:
        p = joints_up[:, wrist]
        m = _frames(t)
        speed = np.full(len(p), 0.0)
        speed[m:] = np.linalg.norm(p[m:] - p[:-m], axis=1) / (t[m:] - t[:-m])
        fast = speed >= MIN_SPEED
        above = p[:, 2] > joints_up[:, shoulder, 2]
        if not (fast & above).any():
            continue
        hand = p[:, 2] + HAND_EXTENSION * (p[:, 2] - joints_up[:, elbow, 2])
        k = int(np.argmax(speed))
        candidate = {
            "speed": float(speed[k]),
            "k": k,
            "peak_t": float((t[k] + t[k - m]) / 2),
            "reach": float(hand[fast].max()),
            "wrist": wrist,
        }
        if best is None or candidate["speed"] > best["speed"]:
            best = candidate
    return best


def visible_speed(
    joints_up: NDArray[np.float64], t: NDArray[np.float64], swing: dict[str, float], camera: Camera
) -> float:
    """The 3D peak speed without its component along the camera's horizontal line of sight."""
    k, wrist = int(swing["k"]), int(swing["wrist"])
    m = _frames(t)
    velocity = (joints_up[k, wrist] - joints_up[k - m, wrist]) / (t[k] - t[k - m])
    feet = joints_up[k, 15:17, :2].mean(axis=0)
    normal = feet - camera.position[:2]
    normal /= np.linalg.norm(normal)
    across = velocity.copy()
    across[:2] -= np.dot(velocity[:2], normal) * normal
    return float(np.linalg.norm(across))


def run_swing(
    points: NDArray[np.float64],
    scores: NDArray[np.float32],
    found: NDArray[np.bool_],
    t_ns: NDArray[np.int64],
    camera: Camera,
) -> list[Event]:
    """``arm_swing`` over one camera's track of the subject."""
    analyzer = ArmSwing(camera=camera, speed_span_s=SPAN_S)
    events: list[Event] = []
    last = int(np.flatnonzero(found)[-1]) if found.any() else -1
    for f in range(len(points)):
        if not found[f]:
            continue
        p = points[f]
        lo, hi = np.nanmin(p, axis=0), np.nanmax(p, axis=0)
        pose = KeypointsResult(
            stream="cam",
            skeleton="coco17",
            boxes=np.array([[lo[0], lo[1], hi[0], hi[1]]], np.float32),
            box_scores=np.ones(1, np.float32),
            points=p[None].astype(np.float32),
            point_scores=scores[f][None].astype(np.float32),
            valid=np.isfinite(p).all(axis=1)[None],
        )
        tracks = TracksResult(
            source_output="pose",
            track_ids=np.zeros(1, np.int64),
            hits=np.full(1, 10, np.int64),
            confirmed=np.ones(1, bool),
        )
        ts = Timestamp(int(t_ns[f]), "cam")
        obs = Observation(obs_id=f, source_id="sportspose", t=ts, streams={"cam": _PIXEL(ts)})
        out = analyzer.update(
            AnalysisInput(
                observation=obs, predictions={"pose": pose, "tracks": tracks}, final=f == last
            )
        )
        events.extend(out["swings"].events)  # type: ignore[attr-defined]
    return events


def stats(values: list[float]) -> str:
    """Bias / p50 / p90 of an error list."""
    if not values:
        return "- / - / -"
    v = np.array(values)
    return f"{np.median(v):+.2f} / {np.median(np.abs(v)):.2f} / {np.percentile(np.abs(v), 90):.2f}"


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_root = Path(os.environ.get("VISIONARCH_DATA", ".")) / "volleyball/SportsPose"
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--cache", type=Path, default=Path("outputs/sportspose_rtmpose"))
    parser.add_argument("--motions", nargs="*", default=["volley"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--speed-span-s", type=float, default=SPAN_S)
    parser.add_argument("--sessions", nargs="*", default=None, help="e.g. S18 S19 (default: all)")
    args = parser.parse_args()
    globals()["SPAN_S"] = args.speed_span_s
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    gt_speeds: list[float] = []
    sessions = sorted(
        p
        for p in (args.root / "data/indoors").glob("S*")
        if args.sessions is None or p.name in args.sessions
    )
    for session in sessions:
        calib = load_pickle(session / "calib.pkl")
        for motion in args.motions:
            for seq in sorted((session / motion).glob("*.npy")):
                timing = load_pickle(seq.with_name(seq.stem + "_timing.pkl"))
                joints = np.load(seq, allow_pickle=False)
                up = joints * np.array([1.0, -1.0, -1.0])
                times_ms = np.asarray(timing["times_ms"], np.int64)
                t_ref = (times_ms[0] - times_ms[0, 0]) / 1e3
                truth = gt_swing(up, t_ref)
                if truth is not None:
                    gt_speeds.append(truth["speed"])
                video_dir = args.root / "videos" / Path(*[str(s) for s in timing["video_path"]])
                for c, cam in enumerate(calib["calibration"]):
                    turns = int(calib["numtimesrot90clockwise"][c])
                    cap = cv2.VideoCapture(str(video_dir / f"CAM{c}.avi"))
                    size = (
                        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920,
                        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1200,
                    )
                    cap.release()
                    camera = world_camera(cam, turns, size)
                    t_ns = (times_ms[c] - times_ms[0, 0]) * 1_000_000
                    exact = project(joints, cam, turns, size, distort=False)
                    inputs = {"exact": (exact, np.ones(exact.shape[:2], np.float32))}
                    cache = (
                        args.cache / "indoors" / session.name / motion / f"{seq.stem}_cam{c}.npz"
                    )
                    if cache.is_file():
                        with np.load(cache, allow_pickle=False) as z:
                            pts = undistort(z["points"].astype(np.float64), cam, turns, size)
                            pts[~z["found"]] = np.nan
                            inputs["rtmpose"] = (pts, z["scores"])
                    for name, (pts, scores) in inputs.items():
                        found = np.isfinite(pts).all(axis=(1, 2))
                        events = run_swing(pts, scores, found, t_ns, camera)
                        key = name
                        if truth is None:
                            counts[key]["false"] += bool(events)
                            continue
                        counts[key]["gt"] += 1
                        if not events:
                            continue
                        counts[key]["found"] += 1
                        e = max(events, key=lambda e: e.values["peak_wrist_speed_mps"])
                        v = e.values
                        seen = visible_speed(up, t_ref, truth, camera)
                        rows[key].append(
                            {
                                "speed": v["peak_wrist_speed_mps"] - truth["speed"],
                                "speed_rel": v["peak_wrist_speed_mps"] / truth["speed"] - 1,
                                "visible": v["peak_wrist_speed_mps"] - seen,
                                "visible_share": seen / truth["speed"],
                                "reach_cm": 100 * (v["hand_reach_height_m"] - truth["reach"]),
                                "peak_t_ms": 1e3 * (v["peak_t_s"] - truth["peak_t"]),
                            }
                        )
    g = np.array(gt_speeds)
    print(
        f"3D: {len(g)} overhand swings; peak wrist speed p10 / p50 / p90 = "
        f"{np.percentile(g, 10):.1f} / {np.median(g):.1f} / {np.percentile(g, 90):.1f} m/s\n"
    )
    print(
        "| input | 3D swings x views | found | false (no 3D swing) "
        "| speed vs 3D bias / p50 / p90 (m/s) | relative (%) | speed vs visible part (m/s) "
        "| hand reach (cm) | peak time (ms) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    report: dict[str, Any] = {}
    for key in ("exact", "rtmpose"):
        r = rows[key]
        n = counts[key]
        rel = [100 * x["speed_rel"] for x in r]
        print(
            f"| {key} | {n['gt']} | {n['found'] / max(n['gt'], 1):.0%} | {n['false']} "
            f"| {stats([x['speed'] for x in r])} | {stats(rel)} "
            f"| {stats([x['visible'] for x in r])} | {stats([x['reach_cm'] for x in r])} "
            f"| {stats([x['peak_t_ms'] for x in r])} |"
        )
        share = [x["visible_share"] for x in r]
        report[key] = {"counts": dict(n), "rows": len(r)}
        if share:
            print(
                f"\n{key}: visible share of the 3D peak speed p10 / p50 = "
                f"{np.percentile(share, 10):.2f} / {np.median(share):.2f}"
            )
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
