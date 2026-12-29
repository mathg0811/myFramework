"""Render one SportsPose jump with the pose model's keypoints and the measured heights (#101).

Usage:
    uv run python projects/volleyball_pose/scripts/render_sportspose_flight.py S00 jump0003
        [--camera 0] [--root $VISIONARCH_DATA/volleyball/SportsPose]
        [--cache outputs/sportspose_rtmpose] [--out outputs/render] [--slow 3]

Needs the keypoint cache of ``eval_sportspose_rtmpose.py``. Writes ``<session>_<seq>_cam<c>.mp4``
(slowed down ``--slow`` times) and a ``.jpg`` contact sheet of take-off, apex, and landing.

Drawn: the model's skeleton (orange left, blue right), the 3D ground truth projected (thin white),
the centre-of-mass trace, the phase (ground / air), and at the apex the measured jump height
(CoM apex above the floor, world coordinates, D-054) next to the 3D value.

The output shows SportsPose frames: tier B (D-053), for private review only, never published.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
import itertools

from eval_sportspose_flights import gt_flights, load_pickle, project, undistort, world_camera
from eval_sportspose_rtmpose import run_flights

from visionarch.shared.core.skeletons import COCO17
from visionarch.shared.ops.kinematics import centre_of_mass

_LEFT, _RIGHT, _CENTRE = (0, 140, 255), (255, 120, 0), (80, 200, 80)
_ROTATE = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _colour(a: int, b: int) -> tuple[int, int, int]:
    names = COCO17.keypoints
    if names[a].startswith("left") and names[b].startswith("left"):
        return _LEFT
    if names[a].startswith("right") and names[b].startswith("right"):
        return _RIGHT
    return _CENTRE


def _skeleton(
    image: NDArray[np.uint8],
    points: NDArray[np.float64],
    ok: NDArray[np.bool_],
    *,
    thin: bool = False,
) -> None:
    width = 1 if thin else 3
    for a, b in COCO17.edges:
        if ok[a] and ok[b]:
            pa = (int(points[a, 0]), int(points[a, 1]))
            pb = (int(points[b, 0]), int(points[b, 1]))
            colour = (255, 255, 255) if thin else _colour(a, b)
            cv2.line(image, pa, pb, colour, width, cv2.LINE_AA)
    if not thin:
        for p, good in zip(points, ok, strict=True):
            if good:
                cv2.circle(image, (int(p[0]), int(p[1])), 4, (255, 255, 255), -1, cv2.LINE_AA)


def _text(image: NDArray[np.uint8], text: str, org: tuple[int, int], scale: float = 1.0) -> None:
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_root = Path(os.environ.get("VISIONARCH_DATA", ".")) / "volleyball/SportsPose"
    parser.add_argument("session")
    parser.add_argument("sequence", help="e.g. jump0003")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--place", default="indoors")
    parser.add_argument("--cache", type=Path, default=Path("outputs/sportspose_rtmpose"))
    parser.add_argument("--out", type=Path, default=Path("outputs/render"))
    parser.add_argument("--slow", type=float, default=3.0)
    args = parser.parse_args()

    motion = "".join(ch for ch in args.sequence if ch.isalpha())
    session = args.root / "data" / args.place / args.session
    seq = session / motion / f"{args.sequence}.npy"
    timing = load_pickle(seq.with_name(seq.stem + "_timing.pkl"))
    calib = load_pickle(session / "calib.pkl")
    c = args.camera
    cam = calib["calibration"][c]
    turns = int(calib["numtimesrot90clockwise"][c])
    video = args.root / "videos" / Path(*[str(s) for s in timing["video_path"]]) / f"CAM{c}.avi"
    cache_file = args.cache / args.place / args.session / motion / f"{args.sequence}_cam{c}.npz"
    with np.load(cache_file, allow_pickle=False) as z:
        points, scores, found = z["points"], z["scores"], z["found"]

    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    joints = np.load(seq, allow_pickle=False)
    times_ms = np.asarray(timing["times_ms"], np.int64)
    frames = np.asarray(timing["video_index"][c], np.int64)
    t = (times_ms[c] - times_ms[0, 0]) / 1e3
    ref = project(joints, cam, turns, size)
    gt = gt_flights(joints, (times_ms[0] - times_ms[0, 0]) / 1e3, 0.03)

    ideal = undistort(points.astype(np.float64), cam, turns, size)
    camera = world_camera(cam, turns, size)
    events = run_flights(
        ideal.astype(np.float32),
        scores,
        found,
        (times_ms[c] - times_ms[0, 0]) * 1_000_000,
        0.3,
        camera,
    )
    com, _ = centre_of_mass(points, scores >= 0.3)
    print(f"{len(gt)} flights in 3D, {len(events)} detected")
    for e in events:
        v = e.values
        print(
            f"  take-off {e.t_start.t_ns / 1e9:.3f} s, landing {e.t_end.t_ns / 1e9:.3f} s: "
            f"CoM apex {v.get('com_apex_height_m', float('nan')):.3f} m, "
            f"hand {v.get('hand_peak_height_m', float('nan')):.3f} m"
        )
    for g in gt:
        print(
            f"  3D: take-off {g['t0']:.3f} s, landing {g['t1']:.3f} s: "
            f"CoM apex {g['com_apex']:.3f} m"
            f", hand {g['hand_peak']:.3f} m"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.session}_{args.sequence}_cam{c}"
    writer: cv2.VideoWriter | None = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    position = int(frames[0])
    trace: list[tuple[int, int]] = []
    keyframes: dict[str, NDArray[np.uint8]] = {}
    key_times: dict[str, float] = {}
    if events:
        e = events[0]
        key_times = {
            "take-off": e.t_start.t_ns / 1e9,
            "apex": e.values["apex_t_s"],
            "landing": e.t_end.t_ns / 1e9,
        }
    for f, index in enumerate(frames):
        ok = True
        while ok and position <= index:
            ok, decoded = cap.read()
            position += 1
        if not ok:
            break
        image = np.asarray(decoded, np.uint8)
        if turns % 4:
            image = np.asarray(cv2.rotate(image, _ROTATE[turns % 4]), np.uint8)
        _skeleton(image, ref[f], np.ones(17, bool), thin=True)
        if found[f]:
            _skeleton(image, points[f].astype(np.float64), scores[f] >= 0.3)
            if np.isfinite(com[f]).all():
                trace.append((int(com[f, 0]), int(com[f, 1])))
        for a, b in itertools.pairwise(trace):
            cv2.line(image, a, b, (0, 255, 255), 2, cv2.LINE_AA)
        airborne = any(e.t_start.t_ns / 1e9 <= t[f] <= e.t_end.t_ns / 1e9 for e in events)
        _text(image, f"t = {t[f]:.3f} s   {'AIR' if airborne else 'ground'}", (30, 60), 1.4)
        for e in events:
            v = e.values
            if t[f] >= v["apex_t_s"]:
                gt_match = min(gt, key=lambda g: abs(g["t0"] - e.t_start.t_ns / 1e9), default=None)
                truth = f" (3D {gt_match['com_apex']:.2f} m)" if gt_match else ""
                _text(
                    image,
                    f"CoM apex {v.get('com_apex_height_m', float('nan')):.2f} m{truth}",
                    (30, 120),
                    1.2,
                )
                if "hand_peak_height_m" in v:
                    hand_truth = f" (3D {gt_match['hand_peak']:.2f} m)" if gt_match else ""
                    _text(
                        image, f"hand {v['hand_peak_height_m']:.2f} m{hand_truth}", (30, 175), 1.2
                    )
        for name, when in key_times.items():
            if name not in keyframes and t[f] >= when:
                shot = np.asarray(image.copy(), np.uint8)
                _text(shot, name, (30, shot.shape[0] - 40), 2.0)
                keyframes[name] = shot
        if writer is None:
            h, w = image.shape[:2]
            fps = 1e3 / float(np.median(np.diff(t * 1e3))) / args.slow
            writer = cv2.VideoWriter(
                str(args.out / f"{stem}.mp4"), cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h)
            )
        writer.write(image)
    cap.release()
    if writer is not None:
        writer.release()
    if keyframes:
        sheet = np.hstack(  # contact sheet at half size
            [cv2.resize(k, None, fx=0.5, fy=0.5) for k in keyframes.values()]
        )
        cv2.imwrite(str(args.out / f"{stem}.jpg"), sheet)
    print(f"written: {args.out / stem}.mp4 / .jpg")


if __name__ == "__main__":
    main()
