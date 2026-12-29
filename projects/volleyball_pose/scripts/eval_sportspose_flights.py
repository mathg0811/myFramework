"""Validate ``flight_phases`` against SportsPose 3D ground truth (#95, tier B per D-053).

Usage:
    uv run python projects/volleyball_pose/scripts/eval_sportspose_flights.py
        [--root $VISIONARCH_DATA/volleyball/SportsPose/data] [--motions jump volley]
        [--noise 0 0.005 0.01] [--out results.json]

SportsPose gives 3D COCO-17 joints in metres (z points down) at about 90 fps, recorded by seven
calibrated cameras. For every sequence:

1. **Ground truth from 3D**: the lower ankle's height above the floor (its median over the sequence:
   most frames are on the ground) marks the flights (above ``--gt-contact-m``); the jump height is
   the rise of the 3D centre of mass from take-off to apex. The world z axis is close to vertical
   (the measured airborne acceleration along it is about g).
2. **2D input**: the 3D joints projected through each camera (with its lens distortion, turned
   upright as the videos are), optionally with Gaussian keypoint noise as a fraction of the box
   height.
3. ``flight_phases`` runs on each camera's 2D track; its flights are matched to the ground-truth
   flights by time overlap.

No video is needed. The 2D keypoints are exact projections, so this measures the method (timing
thresholds, gravity fit, perspective), not the pose model. The same comparison on real pose-model
keypoints is ``eval_sportspose_rtmpose.py`` (#99).

SportsPose is licensed for academic use only (cite Ingwersen et al., CVSports 2023). Only aggregate
metrics may be published.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from visionarch.modules.analysis.flight import FlightPhases
from visionarch.shared.core import AnalysisInput, Event, KeypointsResult, TracksResult
from visionarch.shared.core.observation import Image, Observation
from visionarch.shared.core.types import Timestamp
from visionarch.shared.ops.geometry import Camera, G
from visionarch.shared.ops.kinematics import centre_of_mass

_NUMPY_ONLY = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyUnpickler(pickle.Unpickler):
    """Loads numpy arrays and plain containers only; any other class is refused."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _NUMPY_ONLY:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return getattr(importlib.import_module(module.replace("numpy.core", "numpy._core")), name)


def load_pickle(path: Path) -> Any:
    """Read a SportsPose ``.pkl`` (numpy arrays in dicts and lists) without running code."""
    with path.open("rb") as file:
        return _NumpyUnpickler(file).load()


HAND_EXTENSION = 0.37  # FlightPhases default: wrist to palm centre, fraction of the forearm


def error_row(flight: dict[str, float], v: dict[str, float]) -> dict[str, float]:
    """Errors of one matched flight event (measured minus ground truth)."""
    ratio = v["scale_gravity_over_stature"]
    return {
        "d_apex_cm": 100 * (v["com_apex_height_m"] - flight["com_apex"]),
        "d_wrist_cm": 100 * (v["wrist_peak_height_m"] - flight["wrist_peak"]),
        "d_hand_cm": 100 * (v["hand_peak_height_m"] - flight["hand_peak"]),
        "d_apex_gravity_cm": 100 * (v["com_apex_height_gravity_m"] - flight["com_apex"]),
        "dT_ms": 1e3 * (v["flight_time_s"] - flight["T"]),
        "dh_T_cm": 100 * (v["height_flight_time_m"] - flight["com_rise"]),
        "dh_com_cm": 100 * (v["com_rise_gravity_m"] - flight["com_rise"]),
        "scale_ratio": ratio,
        "plausible": float(abs(ratio - 1) <= 0.3 and v["fit_residual_px"] <= 5),
    }


def _PIXEL(t: Timestamp) -> Image:  # noqa: N802
    return Image(t=t, pixels=np.zeros((2, 2, 3), np.uint8))


# --- ground truth ---------------------------------------------------------------------------


def gt_flights(
    joints: NDArray[np.float64], t: NDArray[np.float64], contact_m: float
) -> list[dict[str, float]]:
    """Flights of a 3D sequence: start, end, flight time, CoM rise (metres)."""
    height = -joints[..., 2]  # z points down
    foot = height[:, 15:17].min(axis=1)
    floor = float(np.median(foot))  # most frames are on the ground
    com, _ = centre_of_mass(joints[:, :, [0, 2]], np.ones(joints.shape[:2], bool))
    com_h = -com[:, 1]
    side = np.argmax(height[:, 9:11], axis=1)  # the higher wrist, as the analyzer picks it
    rows = np.arange(len(side))
    wrist_h = height[rows, 9 + side]
    hand_h = wrist_h + HAND_EXTENSION * (wrist_h - height[rows, 7 + side])
    airborne = foot > floor + contact_m
    flights = []
    i = 0
    n = len(t)
    while i < n:
        if not airborne[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and airborne[j + 1]:
            j += 1
        if i > 0 and j < n - 1:  # complete flights only

            def cross(a: int, b: int) -> tuple[float, float]:
                w = (floor + contact_m - foot[a]) / (foot[b] - foot[a])
                return t[a] + w * (t[b] - t[a]), com_h[a] + w * (com_h[b] - com_h[a])

            t0, com0 = cross(i - 1, i)
            t1, _ = cross(j + 1, j)
            rise = float(com_h[i : j + 1].max() - com0)
            if t1 - t0 >= 0.15 and rise >= 0.05:
                flights.append(
                    {
                        "t0": t0,
                        "t1": t1,
                        "T": t1 - t0,
                        "com_rise": rise,
                        "foot_rise": float(foot[i : j + 1].max() - floor),
                        # heights above the floor (world z = 0), D-054
                        "com_apex": float(com_h[i : j + 1].max()),
                        "wrist_peak": float(wrist_h[i : j + 1].max()),
                        "hand_peak": float(hand_h[i : j + 1].max()),
                    }
                )
        i = j + 1
    return flights


# --- projection -----------------------------------------------------------------------------


ANKLE_HEIGHT_M = 0.1  # FlightPhases default; --ankle-height-m overrides
SIZE = (1920, 1200)  # nominal frame size; only the frame of the image coordinates depends on it
_TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # camera frame, 90° cw
_Z_UP = np.diag([1.0, -1.0, -1.0])  # SportsPose world (z down) <-> z up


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


def project(
    joints: NDArray[np.float64],
    cam: dict[str, Any],
    turns: int,
    size: tuple[int, int] = SIZE,
    *,
    distort: bool = True,
) -> NDArray[np.float64]:
    """(F, 17, 2) image points of the camera, turned upright like the frames fed to the model."""
    rvec = cv2.Rodrigues(cam["R"])[0]
    k = cam["k"] if distort else np.zeros(5)
    pts, _ = cv2.projectPoints(joints.reshape(-1, 3), rvec, cam["T"], cam["A"], k)
    raw = np.asarray(pts[:, 0], np.float64).reshape(joints.shape[0], -1, 2)
    return turn_points(raw, turns, *size)


def undistort(
    points: NDArray[np.float64], cam: dict[str, Any], turns: int, size: tuple[int, int]
) -> NDArray[np.float64]:
    """Turned image points without the lens distortion (ideal pinhole, same image frame)."""
    turned = size if turns % 2 == 0 else (size[1], size[0])
    raw = turn_points(points, 4 - turns % 4, *turned)
    flat = raw.reshape(-1, 1, 2).astype(np.float64)
    ideal = cv2.undistortPoints(flat, cam["A"], cam["k"], P=cam["A"]).reshape(raw.shape)
    return turn_points(np.asarray(ideal, np.float64), turns, *size)


def world_camera(cam: dict[str, Any], turns: int, size: tuple[int, int] = SIZE) -> Camera:
    """The calibrated camera for undistorted, turned image points, in a z-up world (metres)."""
    a = np.asarray(cam["A"], np.float64)
    turn = np.linalg.matrix_power(_TURN, turns % 4)
    centre = turn_points(np.array([a[0, 2], a[1, 2]]), turns, *size)
    rotation = turn @ np.asarray(cam["R"], np.float64) @ _Z_UP
    translation = turn @ np.asarray(cam["T"], np.float64).reshape(3)
    width, height = size if turns % 2 == 0 else (size[1], size[0])
    return Camera(
        focal_px=float((a[0, 0] + a[1, 1]) / 2),
        center=(float(centre[0]), float(centre[1])),
        k1=0.0,
        rotation=rotation,
        translation=translation,
        size=(width, height),
    )


def run_camera(
    points: NDArray[np.float64],
    t_ns: NDArray[np.int64],
    noise: float,
    rng: np.random.Generator,
    camera: Camera | None = None,
) -> list[Event]:
    """Run ``flight_phases`` over one camera's 2D track (undistorted points with ``camera``)."""
    analyzer = FlightPhases(stature_m=1.79, camera=camera, ankle_height_m=ANKLE_HEIGHT_M)
    events: list[Event] = []
    for f in range(len(points)):
        p = points[f]
        lo, hi = p.min(axis=0), p.max(axis=0)
        box_h = hi[1] - lo[1]
        if noise > 0:
            p = p + rng.normal(0.0, noise * box_h, p.shape)
        pad = 0.1 * box_h
        box = np.array([[lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad]], np.float32)
        pose = KeypointsResult(
            stream="cam",
            skeleton="coco17",
            boxes=box,
            box_scores=np.ones(1, np.float32),
            points=p[None].astype(np.float32),
            point_scores=np.ones((1, 17), np.float32),
            valid=np.ones((1, 17), bool),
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
                final=f == len(points) - 1,
            )
        )
        events.extend(out["flights"].events)  # type: ignore[attr-defined]
    return events


def match(
    gt: list[dict[str, float]], events: list[Event]
) -> tuple[list[tuple[dict[str, float], Event]], int]:
    """(ground-truth flight, event) pairs by largest time overlap; the unmatched event count."""
    pairs = []
    used: set[int] = set()
    for flight in gt:
        best, overlap = None, 0.0
        for k, e in enumerate(events):
            s, f = e.t_start.t_ns / 1e9, e.t_end.t_ns / 1e9
            o = min(f, flight["t1"]) - max(s, flight["t0"])
            if o > overlap and k not in used:
                best, overlap = k, o
        if best is not None:
            used.add(best)
            pairs.append((flight, events[best]))
    return pairs, len(events) - len(used)


HEIGHTS_HEADER = (
    "| {label} | CoM apex above floor, world (cm) | wrist peak, world (cm) | hand peak, world (cm) "
    "| CoM apex, gravity scale only (cm) |\n|---|---:|---:|---:|---:|"
)


def heights_line(label: str, s: dict[str, Any]) -> str:
    """One row of the floor-referenced heights table (D-054)."""
    return (
        f"| {label} | {fmt(s['apex_cm'])} | {fmt(s['wrist_cm'])} | {fmt(s['hand_cm'])} "
        f"| {fmt(s['apex_gravity_cm'])} |"
    )


def fmt(d: dict[str, float]) -> str:
    """Bias / p50 / p90 of one error statistic."""
    return f"{d['bias']:+.1f} / {d['p50']:.1f} / {d['p90']:.1f}"


# --- report ---------------------------------------------------------------------------------


def summarize(rows: list[dict[str, float]], gt_count: int, false_count: int) -> dict[str, Any]:
    """Recall, false flights, and error statistics (signed median = bias, absolute p50 / p90)."""

    def stats(key: str) -> dict[str, float]:
        v = np.array([r[key] for r in rows])
        if v.size == 0:
            return {"bias": float("nan"), "p50": float("nan"), "p90": float("nan")}
        return {
            "bias": float(np.median(v)),
            "p50": float(np.median(np.abs(v))),
            "p90": float(np.percentile(np.abs(v), 90)),
        }

    return {
        "gt_flights": gt_count,
        "detected": len(rows),
        "recall": len(rows) / max(gt_count, 1),
        "false_flights": false_count,
        "apex_cm": stats("d_apex_cm"),
        "apex_gravity_cm": stats("d_apex_gravity_cm"),
        "wrist_cm": stats("d_wrist_cm"),
        "hand_cm": stats("d_hand_cm"),
        "T_ms": stats("dT_ms"),
        "h_flight_time_cm": stats("dh_T_cm"),
        "h_com_gravity_cm": stats("dh_com_cm"),
        "scale_over_stature": stats("scale_ratio"),
        "plausible_share": float(np.mean([r["plausible"] for r in rows])) if rows else float("nan"),
    }


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_root = Path(os.environ.get("VISIONARCH_DATA", ".")) / "volleyball/SportsPose/data"
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--motions", nargs="*", default=["jump", "volley"])
    parser.add_argument("--noise", nargs="*", type=float, default=[0.0, 0.005, 0.01])
    parser.add_argument("--gt-contact-m", type=float, default=0.03)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ankle-height-m", type=float, default=ANKLE_HEIGHT_M)
    args = parser.parse_args()
    globals()["ANKLE_HEIGHT_M"] = args.ankle_height_m
    rng = np.random.default_rng(0)
    rows: dict[tuple[str, float], list[dict[str, float]]] = defaultdict(list)
    gt_counts: dict[tuple[str, float], int] = defaultdict(int)
    false_counts: dict[tuple[str, float], int] = defaultdict(int)
    gt_physics: list[float] = []
    sessions = sorted(p for p in args.root.glob("*/S*") if (p / "calib.pkl").is_file())
    for session in sessions:
        calib = load_pickle(session / "calib.pkl")
        for motion in args.motions:
            for seq in sorted((session / motion).glob("*.npy")):
                joints = np.load(seq, allow_pickle=False)
                timing = load_pickle(seq.with_name(seq.stem + "_timing.pkl"))
                times_ms = np.asarray(timing["times_ms"], np.int64)
                t_ref = times_ms[0] - times_ms[0, 0]
                gt = gt_flights(joints, t_ref / 1e3, args.gt_contact_m)
                gt_physics += [G * f["T"] ** 2 / 8 - f["com_rise"] for f in gt]
                for c, cam in enumerate(calib["calibration"]):
                    turns = int(calib["numtimesrot90clockwise"][c])
                    points = project(joints, cam, turns, distort=False)
                    camera = world_camera(cam, turns)
                    t_ns = (times_ms[c] - times_ms[0, 0]) * 1_000_000
                    for noise in args.noise:
                        key = (motion, noise)
                        events = run_camera(points, t_ns, noise, rng, camera)
                        pairs, false = match(gt, events)
                        gt_counts[key] += len(gt)
                        false_counts[key] += false
                        rows[key] += [error_row(f, dict(e.values)) for f, e in pairs]
    physics = np.array(gt_physics) * 100
    print(
        f"sessions {len(sessions)}; 3D ground truth: g T²/8 - CoM rise = "
        f"{np.median(physics):+.1f} cm median, "
        f"p90 |·| {np.percentile(np.abs(physics), 90):.1f} cm over {physics.size} flights\n"
    )
    print(
        "| motion | noise (box fraction) | GT flights | recall | false | T bias / p50 / p90 (ms) "
        "| gT²/8 bias / p50 / p90 (cm) | CoM gravity bias / p50 / p90 (cm) | plausible |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    report = {}
    for key in sorted(gt_counts):
        s = summarize(rows[key], gt_counts[key], false_counts[key])
        report[f"{key[0]}@{key[1]}"] = s
        print(
            f"| {key[0]} | {key[1]:.3f} | {s['gt_flights']} | {s['recall']:.0%} "
            f"| {s['false_flights']} "
            f"| {fmt(s['T_ms'])} | {fmt(s['h_flight_time_cm'])} | {fmt(s['h_com_gravity_cm'])} "
            f"| {s['plausible_share']:.0%} |"
        )
    print("\n" + HEIGHTS_HEADER.format(label="motion @ noise"))
    for name, s in report.items():
        print(heights_line(name, s))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
