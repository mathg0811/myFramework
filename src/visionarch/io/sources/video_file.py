"""Video-file source (D-004). OpenCV is imported only here (DP-6, D-031)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from visionarch.core.errors import ConfigError, SourceError
from visionarch.core.io import SOURCES, SourceInfo
from visionarch.core.observation import Image, Observation
from visionarch.core.types import Timestamp
from visionarch.io.data_paths import resolve_data_path


class VideoFileSource:
    """Decodes a video file into observations with one BGR image stream.

    The file is probed at construction, so a missing or unreadable file fails at assembly (DP-2).
    ``obs_id`` is the frame index; timestamps are ``index / fps`` on the clock named after the
    source (constant frame rate; variable-rate input is FM-IN-02, handled later).

    Args:
        path: Video file: a local path or ``data://<path>`` under ``$VISIONARCH_DATA``.
        stream: Image stream name.
        source_id: Source id; defaults to the file stem.
        stride: Keep every ``stride``-th frame (``obs_id`` stays the original frame index).
        fallback_fps: Rate to assume when the container does not report one.
    """

    def __init__(
        self,
        path: str,
        *,
        stream: str = "cam0",
        source_id: str | None = None,
        stride: int = 1,
        fallback_fps: float = 30.0,
    ) -> None:
        file = resolve_data_path(path)
        if not file.is_file():
            raise ConfigError(f"video file not found: {file}")
        if stride < 1 or fallback_fps <= 0:
            raise ConfigError("video source: stride must be >= 1 and fallback_fps > 0")
        probe = cv2.VideoCapture(str(file))
        try:
            if not probe.isOpened():
                raise ConfigError(f"cannot decode video file: {file}")
            fps = float(probe.get(cv2.CAP_PROP_FPS)) or fallback_fps
            frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            probe.release()
        self._path = file
        self._stream = stream
        self._stride = stride
        self._fps = fps if fps > 0 else fallback_fps
        self.info = SourceInfo(
            source_id=source_id or file.stem,
            streams={stream: Image},
            nominal_rate_hz=self._fps / stride,
            length=-(-frames // stride) if frames > 0 else None,
        )
        self._capture: Any = None
        self._index = 0

    def open(self) -> None:
        """Open the decoder at the first frame."""
        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            raise SourceError(f"cannot open video file: {self._path}")
        self._capture = capture
        self._index = 0

    def read(self) -> Observation | None:
        """Next kept frame, or ``None`` at the end of the file."""
        if self._capture is None:
            raise SourceError("video source read before open")
        while True:
            ok, frame = self._capture.read()
            if not ok:
                return None
            index = self._index
            self._index += 1
            if index % self._stride == 0:
                return self._observation(index, frame)

    def close(self) -> None:
        """Release the decoder."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _observation(self, index: int, frame: Any) -> Observation:
        pixels = np.ascontiguousarray(frame, dtype=np.uint8)
        t = Timestamp(round(index * 1e9 / self._fps), self.info.source_id)
        return Observation(
            obs_id=index,
            source_id=self.info.source_id,
            t=t,
            streams={self._stream: Image(t=t, pixels=pixels, color="bgr")},
        )


SOURCES.add("video_file", VideoFileSource)
