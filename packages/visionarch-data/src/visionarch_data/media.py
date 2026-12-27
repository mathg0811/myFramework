"""Media probing (OpenCV adapter; DP-6)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError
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


def read_frames(path: Path, indices: Sequence[int]) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Decode the requested frames of a video, in ascending order (BGR uint8)."""
    wanted = set(indices)
    if not wanted:
        return
    last = max(wanted)
    capture = cv2.VideoCapture(str(path))
    try:
        index = 0
        while index <= last and capture.grab():
            if index in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    yield index, np.ascontiguousarray(frame, dtype=np.uint8)
            index += 1
    finally:
        capture.release()


def write_jpeg(path: Path, pixels: NDArray[np.uint8], quality: int = 95) -> None:
    """Write a BGR image as JPEG, creating parent directories.

    Raises:
        ConfigError: If the image cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise ConfigError(f"cannot write image {path}")
