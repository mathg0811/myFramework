"""Synthetic source: deterministic generated frames, for demos and tests without media files."""

from __future__ import annotations

import numpy as np

from visionarch.shared.core.errors import ConfigError, SourceError
from visionarch.shared.core.io import SOURCES, SourceInfo
from visionarch.shared.core.observation import Image, Observation
from visionarch.shared.core.types import Timestamp


class SyntheticSource:
    """A bright square moving across a dark frame, one step per observation.

    Args:
        num_frames: Number of observations before the stream ends.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Nominal rate used for timestamps.
        square: Side of the square in pixels.
        stream: Image stream name.
        source_id: Source id (also the clock name).
    """

    def __init__(
        self,
        *,
        num_frames: int = 60,
        width: int = 320,
        height: int = 240,
        fps: float = 30.0,
        square: int = 40,
        stream: str = "cam0",
        source_id: str = "synthetic",
    ) -> None:
        if num_frames < 0 or width < 1 or height < 1 or fps <= 0:
            raise ConfigError("synthetic source: invalid size, rate, or frame count")
        if not 0 < square <= min(width, height):
            raise ConfigError("synthetic source: square must fit inside the frame")
        self.info = SourceInfo(
            source_id=source_id,
            streams={stream: Image},
            nominal_rate_hz=fps,
            length=num_frames,
        )
        self._num_frames = num_frames
        self._size = (height, width)
        self._fps = fps
        self._square = square
        self._stream = stream
        self._next = 0
        self._open = False

    def open(self) -> None:
        """Start from the first frame."""
        self._next = 0
        self._open = True

    def read(self) -> Observation | None:
        """Next generated frame, or ``None`` after ``num_frames``."""
        if not self._open:
            raise SourceError("synthetic source read before open")
        if self._next >= self._num_frames:
            return None
        index = self._next
        self._next += 1
        height, width = self._size
        pixels = np.full((height, width, 3), 32, np.uint8)
        x = (index * 4) % (width - self._square + 1)
        y = (height - self._square) // 2
        pixels[y : y + self._square, x : x + self._square] = 220
        t = Timestamp(round(index * 1e9 / self._fps), self.info.source_id)
        return Observation(
            obs_id=index,
            source_id=self.info.source_id,
            t=t,
            streams={self._stream: Image(t=t, pixels=pixels)},
        )

    def close(self) -> None:
        """Stop serving frames."""
        self._open = False


SOURCES.add("synthetic", SyntheticSource)
