"""Validate ``flight_phases`` on real pose-model keypoints from the SportsPose videos (#99, tier B).

Usage:
    uv run python projects/volleyball_pose/scripts/eval_sportspose_rtmpose.py
        [--root $VISIONARCH_DATA/volleyball/SportsPose] [--motions jump volley]
        [--config projects/volleyball_pose/configs/track_pose_cuda.yaml]
        [--cache outputs/sportspose_rtmpose] [--limit N] [--out results.json]

Same ground truth and matching as ``eval_sportspose_flights.py`` (#95), but the 2D input is the
output of the configured pose model (``model:`` section of ``--config``) on the recorded frames:

1. Each frame is turned upright (``numtimesrot90clockwise`` of the camera; the videos are stored
   sideways) and passed through the framework's ``TaskModel.predict``.
2. The subject is the person whose box overlaps most with the projected 3D joints' box. The 3D data
   only identifies who to follow; the keypoints themselves come from the model.
3. Keypoint error against the projected 3D joints, as a fraction of the projected box height.
   The 3D joints are a triangulation, not a manual label, so this is model-vs-reference agreement.
4. ``flight_phases`` runs on the subject's track; flights are matched to the 3D flights.

Keypoints are cached per sequence and camera (``--cache``), so the analysis can be re-run without
the GPU. SportsPose is licensed for academic use only (cite Ingwersen et al., CVSports 2023); only
aggregate metrics may be published.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sportspose_flights import (
    _PIXEL,
    fmt,
    gt_flights,
    load_pickle,
    match,
    project,
    summarize,
)

from visionarch.analysis.flight import FlightPhases
from visionarch.config.assemble import BUILTIN_PLUGINS, build_model, import_plugins
from visionarch.config.loader import load_config
from visionarch.core import AnalysisInput, Event, KeypointsResult, TracksResult
from visionarch.core.model import TaskModel
from visionarch.core.observation import Image, Observation
from visionarch.core.types import Timestamp
from visionarch.ops.geometry import G
from visionarch.telemetry.memory import InMemoryMetrics

JOINT_GROUPS = {
    "all": list(range(17)),
    "head": list(range(5)),
    "arms": list(range(5, 11)),
    "hips": [11, 12],
    "knees": [13, 14],
    "ankles": [15, 16],
}
_ROTATE = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}


# --- geometry -------------------------------------------------------------------------------


def turn_points(
    points: NDArray[np.float64], turns: int, width: int, height: int
) -> NDArray[np.float64]:
    """Image points after ``turns`` x 90° clockwise rotation of a ``width`` x ``height`` frame."""
    x, y = points[..., 0], points[..., 1]
    w, h = width, height
    for _ in range(turns % 4):  # clockwise: (x, y) -> (h - 1 - y, x); the frame becomes h x w
        x, y = h - 1 - y, x
        w, h = h, w
    return np.stack([x, y], axis=-1)


def box_iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    """IoU of boxes ``a`` (N, 4) with one box ``b`` (4,)."""
    lo = np.maximum(a[:, :2], b[:2])
    hi = np.minimum(a[:, 2:], b[2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    area = np.prod(a[:, 2:] - a[:, :2], axis=1) + np.prod(b[2:] - b[:2])
    return np.asarray(inter / np.maximum(area - inter, 1e-9), np.float64)


# --- inference ------------------------------------------------------------------------------


def infer_camera(
    model: TaskModel,
    video: Path,
    frames: NDArray[np.int64],
    turns: int,
    ref: NDArray[np.float64],
    batch: int,
) -> dict[str, NDArray[Any]]:
    """Subject keypoints of one camera: points (F, 17, 2), scores (F, 17), found (F,)."""
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    n = len(frames)
    points = np.full((n, 17, 2), np.nan, np.float32)
    scores = np.zeros((n, 17), np.float32)
    found = np.zeros(n, bool)
    position = int(frames[0])
    pending: list[tuple[int, Observation]] = []

    def flush() -> None:
        predictions = model.predict([o for _, o in pending])
        for (f, _), prediction in zip(pending, predictions, strict=True):
            pose = prediction["pose"]
            assert isinstance(pose, KeypointsResult)
            if len(pose.boxes) == 0:
                continue
            lo, hi = ref[f].min(axis=0), ref[f].max(axis=0)
            iou = box_iou(pose.boxes.astype(np.float64), np.concatenate([lo, hi]))
            k = int(np.argmax(iou))
            if iou[k] < 0.3:
                continue
            points[f], scores[f], found[f] = pose.points[k], pose.point_scores[k], True
        pending.clear()

    ok = True
    for f, index in enumerate(frames):
        while ok and position <= index:  # sequential decoding; the indices are increasing
            ok, decoded = cap.read()
            position += 1
        if not ok:
            break
        image = np.asarray(decoded, np.uint8)
        if turns % 4:
            image = np.asarray(cv2.rotate(image, _ROTATE[turns % 4]), np.uint8)
        ts = Timestamp(f, "cam0")
        pending.append(
            (
                f,
                Observation(
                    obs_id=f,
                    source_id="sportspose",
                    t=ts,
                    streams={"cam0": Image(t=ts, pixels=image, color="bgr")},
                ),
            )
        )
        if len(pending) == batch:
            flush()
    if pending:
        flush()
    cap.release()
    return {"points": points, "scores": scores, "found": found}


# --- analysis -------------------------------------------------------------------------------


def run_flights(
    points: NDArray[np.float32],
    scores: NDArray[np.float32],
    found: NDArray[np.bool_],
    t_ns: NDArray[np.int64],
    score_threshold: float,
) -> list[Event]:
    """``flight_phases`` over the subject's keypoints; frames without the subject are skipped."""
    analyzer = FlightPhases(stature_m=1.79)
    events: list[Event] = []
    last = int(np.flatnonzero(found)[-1]) if found.any() else -1
    for f in range(len(points)):
        if not found[f]:
            continue
        p = points[f]
        lo, hi = p.min(axis=0), p.max(axis=0)
        pad = 0.1 * (hi[1] - lo[1])
        pose = KeypointsResult(
            stream="cam",
            skeleton="coco17",
            boxes=np.array([[lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad]], np.float32),
            box_scores=np.ones(1, np.float32),
            points=p[None].astype(np.float32),
            point_scores=scores[f][None],
            valid=(scores[f] >= score_threshold)[None],
        )
        tracks = TracksResult(
            source_output="pose",
            track_ids=np.zeros(1, np.int64),
            hits=np.full(1, 10, np.int64),
            confirmed=np.ones(1, bool),
        )
        ts = Timestamp(int(t_ns[f]), "cam")
        observation = Observation(
            obs_id=f, source_id="sportspose", t=ts, streams={"cam": _PIXEL(ts)}
        )
        out = analyzer.update(
            AnalysisInput(
                observation=observation,
                predictions={"pose": pose, "tracks": tracks},
                final=f == last,
            )
        )
        events.extend(out["flights"].events)  # type: ignore[attr-defined]
    return events


def keypoint_errors(
    points: NDArray[np.float32], found: NDArray[np.bool_], ref: NDArray[np.float64]
) -> NDArray[np.float64]:
    """(frames found, 17) distance to the reference as a fraction of the reference box height."""
    box_h = ref[..., 1].max(axis=1) - ref[..., 1].min(axis=1)
    d = np.linalg.norm(points.astype(np.float64) - ref, axis=-1) / box_h[:, None]
    return np.asarray(d[found], np.float64)


# --- main -----------------------------------------------------------------------------------

_MODEL: TaskModel | None = None


def _init_worker(config_path: str) -> None:
    global _MODEL
    import_plugins(BUILTIN_PLUGINS, optional=True)
    _MODEL = build_model(load_config(config_path).model, "model", InMemoryMetrics())


def _infer_job(job: dict[str, Any]) -> str:
    """Run the model over one camera of one sequence and write its cache file."""
    assert _MODEL is not None
    kp = infer_camera(_MODEL, job["video"], job["frames"], job["turns"], job["ref"], job["batch"])
    job["cache_file"].parent.mkdir(parents=True, exist_ok=True)
    tmp = job["cache_file"].with_suffix(".tmp.npz")
    np.savez_compressed(tmp, points=kp["points"], scores=kp["scores"], found=kp["found"])
    tmp.replace(job["cache_file"])
    return str(job["cache_file"])


def sequences(root: Path, motions: list[str], limit: int) -> list[dict[str, Any]]:
    """Every (sequence, camera) with a video: paths, frames, timing, projected reference."""
    items = []
    sessions = sorted(p for p in (root / "data").glob("*/S*") if (p / "calib.pkl").is_file())
    for session in sessions:
        calib = load_pickle(session / "calib.pkl")
        for motion in motions:
            for seq in sorted((session / motion).glob("*.npy"))[: limit or None]:
                timing = load_pickle(seq.with_name(seq.stem + "_timing.pkl"))
                video_dir = root / "videos" / Path(*[str(s) for s in timing["video_path"]])
                if not video_dir.is_dir():
                    continue
                items.append(
                    {
                        "session": session,
                        "motion": motion,
                        "seq": seq,
                        "calib": calib,
                        "timing": timing,
                        "video_dir": video_dir,
                    }
                )
    return items


def camera_jobs(item: dict[str, Any], cache_root: Path, batch: int) -> list[dict[str, Any]]:
    """One job per camera of a sequence."""
    joints = np.load(item["seq"], allow_pickle=False)
    session, motion, seq = item["session"], item["motion"], item["seq"]
    jobs = []
    for c, cam in enumerate(item["calib"]["calibration"]):
        turns = int(item["calib"]["numtimesrot90clockwise"][c])
        video = item["video_dir"] / f"CAM{c}.avi"
        cap = cv2.VideoCapture(str(video))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        raw = project(joints, cam, 0) - 10_000.0
        jobs.append(
            {
                "camera": c,
                "video": video,
                "frames": np.asarray(item["timing"]["video_index"][c], np.int64),
                "turns": turns,
                "ref": turn_points(raw, turns, width, height),
                "batch": batch,
                "cache_file": cache_root
                / session.parent.name
                / session.name
                / motion
                / f"{seq.stem}_cam{c}.npz",
            }
        )
    return jobs


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_root = Path(os.environ.get("VISIONARCH_DATA", ".")) / "volleyball/SportsPose"
    here = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--motions", nargs="*", default=["jump", "volley"])
    parser.add_argument("--config", type=Path, default=here / "configs/track_pose_cuda.yaml")
    parser.add_argument("--cache", type=Path, default=Path("outputs/sportspose_rtmpose"))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4, help="inference processes")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--gt-contact-m", type=float, default=0.03)
    parser.add_argument("--limit", type=int, default=0, help="sequences per motion (0 = all)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    items = sequences(args.root, args.motions, args.limit)
    jobs = [j for item in items for j in camera_jobs(item, args.cache, args.batch)]
    todo = [j for j in jobs if not j["cache_file"].is_file()]
    print(f"{len(items)} sequences, {len(jobs)} camera tracks, {len(todo)} to infer", flush=True)
    if todo:
        started = time.monotonic()
        with ProcessPoolExecutor(
            args.workers, initializer=_init_worker, initargs=(str(args.config),)
        ) as pool:
            for k, _ in enumerate(pool.map(_infer_job, todo), 1):
                if k % 7 == 0 or k == len(todo):
                    rate = k / (time.monotonic() - started)
                    eta = (len(todo) - k) / rate / 60
                    print(f"inferred {k}/{len(todo)}  ({eta:.0f} min left)", flush=True)

    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    gt_counts: dict[str, int] = defaultdict(int)
    false_counts: dict[str, int] = defaultdict(int)
    errors: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    coverage: dict[str, list[float]] = defaultdict(list)
    for item in items:
        motion = item["motion"]
        joints = np.load(item["seq"], allow_pickle=False)
        times_ms = np.asarray(item["timing"]["times_ms"], np.int64)
        gt = gt_flights(joints, (times_ms[0] - times_ms[0, 0]) / 1e3, args.gt_contact_m)
        for job in camera_jobs(item, args.cache, args.batch):
            with np.load(job["cache_file"], allow_pickle=False) as z:
                kp = {k: z[k] for k in ("points", "scores", "found")}
            coverage[motion].append(float(kp["found"].mean()))
            errors[motion].append(keypoint_errors(kp["points"], kp["found"], job["ref"]))
            t_ns = (times_ms[job["camera"]] - times_ms[0, 0]) * 1_000_000
            events = run_flights(
                kp["points"], kp["scores"], kp["found"], t_ns, args.score_threshold
            )
            pairs, false = match(gt, events)
            gt_counts[motion] += len(gt)
            false_counts[motion] += false
            for flight, e in pairs:
                v = e.values
                ratio = v["scale_gravity_over_stature"]
                rows[motion].append(
                    {
                        "dT_ms": 1e3 * (v["flight_time_s"] - flight["T"]),
                        "dh_T_cm": 100 * (v["height_flight_time_m"] - flight["com_rise"]),
                        "dh_com_cm": 100 * (v["com_rise_gravity_m"] - flight["com_rise"]),
                        "scale_ratio": ratio,
                        "plausible": float(abs(ratio - 1) <= 0.3 and v["fit_residual_px"] <= 5),
                    }
                )

    print(f"\n{len(items)} sequences; G = {G}\n")
    print("Keypoint distance to the projected 3D joints (fraction of box height), p50 / p90:\n")
    print("| motion | subject found | " + " | ".join(JOINT_GROUPS) + " |")
    print("|---|---:|" + "---:|" * len(JOINT_GROUPS))
    report: dict[str, Any] = {}
    for motion in sorted(errors):
        err = np.concatenate(errors[motion]) if errors[motion] else np.zeros((0, 17))
        cells = []
        report[motion] = {"subject_found": float(np.mean(coverage[motion])), "keypoints": {}}
        for name, idx in JOINT_GROUPS.items():
            d = err[:, idx].ravel()
            p50, p90 = float(np.median(d)), float(np.percentile(d, 90))
            report[motion]["keypoints"][name] = {"p50": p50, "p90": p90}
            cells.append(f"{p50:.3f} / {p90:.3f}")
        print(f"| {motion} | {np.mean(coverage[motion]):.1%} | " + " | ".join(cells) + " |")
    print(
        "\n| motion | GT flights | recall | false | T bias / p50 / p90 (ms) "
        "| gT²/8 bias / p50 / p90 (cm) | CoM gravity bias / p50 / p90 (cm) | plausible |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for motion in sorted(gt_counts):
        s = summarize(rows[motion], gt_counts[motion], false_counts[motion])
        report[motion]["flights"] = s
        print(
            f"| {motion} | {s['gt_flights']} | {s['recall']:.0%} | {s['false_flights']} "
            f"| {fmt(s['T_ms'])} | {fmt(s['h_flight_time_cm'])} | {fmt(s['h_com_gravity_cm'])} "
            f"| {s['plausible_share']:.0%} |"
        )
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
