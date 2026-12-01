"""Media probing (OpenCV adapter; DP-6)."""

from __future__ import annotations

from pathlib import Path

import cv2

from visionarch.core.errors import ConfigError
from visionarch_data.contracts import MediaInfo


def probe_media(path: Path) -> MediaInfo:
    """Resolution, frame rate, and frame count of a video file.

    Raises:
        ConfigError: If the file cannot be decoded or reports no frames.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ConfigError(f"cannot decode media file: {path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if min(width, height, frames) < 1 or fps <= 0:
        raise ConfigError(f"{path}: the container reports no usable video stream")
    return MediaInfo(width=width, height=height, fps=fps, frames=frames)
