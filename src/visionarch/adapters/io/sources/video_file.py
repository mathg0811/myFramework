"""Video-file source (D-004). OpenCV is imported only here (DP-6, D-031)."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from visionarch.adapters.io.data_paths import resolve_data_path
from visionarch.shared.core.errors import ConfigError, SourceError
from visionarch.shared.core.io import SOURCES, SourceInfo
from visionarch.shared.core.metrics import NULL_METRICS, Metrics
from visionarch.shared.core.observation import Image, Observation
from visionarch.shared.core.types import Timestamp


class VideoFileSource:
    """Decodes a video file into observations with one BGR image stream.

    The file is probed at construction, so a missing or unreadable file fails at assembly (DP-2).
    ``obs_id`` is the frame index; timestamps are ``index / fps`` on the clock named after the
    source (constant frame rate; variable-rate input is FM-IN-02, handled later).

    By default frames are delivered as fast as the pipeline accepts them (throughput, offline
    processing). With ``realtime`` the file plays back like a live camera: each frame is released
    at its timestamp, and a frame whose successor is already due when it would be read is skipped,
    because a camera would have overwritten it (counted as ``source.skipped``). End-to-end latency
    is then the latency a live system would show.

    Args:
        path: Video file: a local path or ``data://<path>`` under ``$VISIONARCH_DATA``.
        stream: Image stream name.
        source_id: Source id; defaults to the file stem.
        stride: Keep every ``stride``-th frame (``obs_id`` stays the original frame index).
        fallback_fps: Rate to assume when the container does not report one.
        realtime: Play back at the frame rate, skipping frames the pipeline is too slow for.
        metrics: Metrics sink; counts ``source.skipped``.
    """

    def __init__(
        self,
        path: str,
        *,
        stream: str = "cam0",
        source_id: str | None = None,
        stride: int = 1,
        fallback_fps: float = 30.0,
        realtime: bool = False,
        metrics: Metrics = NULL_METRICS,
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
        self._realtime = realtime
        self._metrics = metrics
        self._start: float | None = None

    def open(self) -> None:
        """Open the decoder at the first frame."""
        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            raise SourceError(f"cannot open video file: {self._path}")
        self._capture = capture
        self._index = 0
        self._start = None

    def read(self) -> Observation | None:
        """Next kept frame, or ``None`` at the end of the file."""
        if self._capture is None:
            raise SourceError("video source read before open")
        if self._realtime and self._start is None:
            self._start = time.perf_counter()
        while True:
            if not self._capture.grab():  # decode only the frames that are delivered
                return None
            index = self._index
            self._index += 1
            if index % self._stride:
                continue
            if self._realtime and self._superseded(index):
                self._metrics.count("source.skipped", source=self.info.source_id)
                continue
            ok, frame = self._capture.retrieve()
            if not ok:
                raise SourceError(f"cannot decode frame {index} of {self._path}")
            if self._realtime:
                self._wait_until(index)
            return self._observation(index, frame)

    def close(self) -> None:
        """Release the decoder."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _due(self, index: int) -> float:
        assert self._start is not None
        return self._start + index / self._fps

    def _superseded(self, index: int) -> bool:
        return time.perf_counter() >= self._due(index + self._stride)

    def _wait_until(self, index: int) -> None:
        delay = self._due(index) - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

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
