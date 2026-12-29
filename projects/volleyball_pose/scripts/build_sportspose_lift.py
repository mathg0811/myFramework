"""Build the 2D -> 3D training set of the shared encoder (D-055, #106) from SportsPose (D-056).

Usage:
    uv run python projects/volleyball_pose/scripts/build_sportspose_lift.py
        [--root $VISIONARCH_DATA/volleyball/SportsPose] [--cache outputs/sportspose_rtmpose]
        [--out $VISIONARCH_DATA/derived/sportspose_lift]

One record per (sequence, camera), all frames:

- ``kp``: exact 2D projection of the 3D joints in **normalized camera coordinates**
  (undistorted pixel minus principal point, divided by the focal length; image rotation applied),
  so a model sees perspective, not pixels;
- ``kp_rtm`` / ``score_rtm``: the cached RTMPose-m keypoints of ``eval_sportspose_rtmpose.py`` in
  the same coordinates (NaN where the subject was not found; only jump and volley are cached);
- ``j3d``: 3D joints in the camera frame (x right, y down, z forward), metres;
- ``t``: frame times in seconds.

Splits are by session, so no person is in two splits: indoor S00-S15 train, S16-S17 val,
S18-S21 test; outdoor sessions are an extra test set (other cameras and light). Output: one
``<split>.npz`` with the records concatenated along frames and ``offsets`` marking each record,
plus ``meta.json``. SportsPose is academic-use only (Ingwersen et al., CVSports 2023): the files
stay private, trained weights are not published (DATA_POLICY §1).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_sportspose_flights import load_pickle, project, undistort, world_camera

from visionarch.shared.ops.geometry import Camera

SPLITS = {"val": {"S16", "S17"}, "test": {"S18", "S19", "S20", "S21"}}
MOTIONS = ("jump", "volley", "soccer", "tennis", "throw_baseball")


def split_of(environment: str, session: str) -> str:
    """Split of a session: outdoor sessions are ``outdoor`` (test only)."""
    if environment == "outdoors":
        return "outdoor"
    for name, sessions in SPLITS.items():
        if session in sessions:
            return name
    return "train"


def normalized(pixels: NDArray[np.float64], camera: Camera) -> NDArray[np.float32]:
    """Undistorted pixels -> normalized camera coordinates."""
    out: NDArray[np.float32] = ((pixels - np.asarray(camera.center)) / camera.focal_px).astype(
        np.float32
    )
    return out


def video_size(video: Path) -> tuple[int, int]:
    """Frame size of a camera's video (before rotation)."""
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return size if size[0] > 0 else (1920, 1200)


def records(root: Path, cache: Path, environment: str, session: Path) -> list[dict[str, Any]]:
    """Every (sequence, camera) record of one session."""
    calib = load_pickle(session / "calib.pkl")
    out: list[dict[str, Any]] = []
    for motion in MOTIONS:
        for seq in sorted((session / motion).glob("*.npy")):
            timing = load_pickle(seq.with_name(seq.stem + "_timing.pkl"))
            joints = np.load(seq, allow_pickle=False).astype(np.float64)
            up = joints * np.array([1.0, -1.0, -1.0])
            times_ms = np.asarray(timing["times_ms"], np.int64)
            video_dir = root / "videos" / Path(*[str(s) for s in timing["video_path"]])
            for c, cam in enumerate(calib["calibration"]):
                turns = int(calib["numtimesrot90clockwise"][c])
                size = video_size(video_dir / f"CAM{c}.avi")
                camera = world_camera(cam, turns, size)
                exact = project(joints, cam, turns, size, distort=False)
                j3d = up @ camera.rotation.T + camera.translation
                kp_rtm = np.full(exact.shape, np.nan, np.float32)
                score_rtm = np.zeros(exact.shape[:2], np.float32)
                cached = cache / environment / session.name / motion / f"{seq.stem}_cam{c}.npz"
                if cached.is_file():
                    with np.load(cached, allow_pickle=False) as z:
                        pts = undistort(z["points"].astype(np.float64), cam, turns, size)
                        pts[~z["found"]] = np.nan
                        kp_rtm = normalized(pts, camera)
                        score_rtm = np.where(z["found"][:, None], z["scores"], 0).astype(np.float32)
                out.append(
                    {
                        "kp": normalized(exact, camera),
                        "kp_rtm": kp_rtm,
                        "score_rtm": score_rtm,
                        "j3d": j3d.astype(np.float32),
                        "t": ((times_ms[c] - times_ms[c, 0]) / 1e3).astype(np.float32),
                        "meta": {
                            "environment": environment,
                            "session": session.name,
                            "motion": motion,
                            "sequence": seq.stem,
                            "camera": c,
                            "rtm": bool(cached.is_file()),
                        },
                    }
                )
    return out


def write(out: Path, split: str, items: list[dict[str, Any]]) -> None:
    """Concatenate a split's records into ``<split>.npz``."""
    lengths = [len(r["t"]) for r in items]
    arrays = {
        k: np.concatenate([r[k] for r in items]) for k in ("kp", "kp_rtm", "score_rtm", "j3d", "t")
    }
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(
        out / f"{split}.npz",
        offsets=offsets,
        kp=arrays["kp"],
        kp_rtm=arrays["kp_rtm"],
        score_rtm=arrays["score_rtm"],
        j3d=arrays["j3d"],
        t=arrays["t"],
    )
    (out / f"{split}.meta.json").write_text(
        json.dumps([r["meta"] for r in items], indent=0), encoding="utf-8"
    )
    print(f"{split}: {len(items)} records, {offsets[-1]} frames")


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = Path(os.environ.get("VISIONARCH_DATA", "."))
    parser.add_argument("--root", type=Path, default=data / "volleyball/SportsPose")
    parser.add_argument("--cache", type=Path, default=Path("outputs/sportspose_rtmpose"))
    parser.add_argument("--out", type=Path, default=data / "derived/sportspose_lift")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict[str, Any]]] = {}
    for environment in ("indoors", "outdoors"):
        for session in sorted((args.root / "data" / environment).glob("S*")):
            items = records(args.root, args.cache, environment, session)
            splits.setdefault(split_of(environment, session.name), []).extend(items)
            print(f"{environment}/{session.name}: {len(items)} records", flush=True)
    for split, items in splits.items():
        write(args.out, split, items)


if __name__ == "__main__":
    main()
