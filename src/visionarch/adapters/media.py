"""Video files and image folders through OpenCV."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from visionarch.adapters.files import FileStore
from visionarch.shared.errors import DependencyFailureError, InvalidInputError
from visionarch.shared.types import (
    Clock,
    Observation,
    Sample,
    Stream,
    StreamKind,
    Timestamp,
)

IMAGES = {".jpg", ".jpeg", ".png", ".bmp"}


def decode_image(content: bytes) -> Stream:
    """An encoded image as a stream at time zero."""
    pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise InvalidInputError("not a readable image")
    rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    return Stream(StreamKind.IMAGE, Timestamp(0, Clock.MEDIA), rgb)


class VideoSource:
    """Frames of one video file.

    ``realtime`` plays at the speed of the recording and skips frames that are already late.
    A file without a frame rate needs ``fps``: a guessed rate would distort every speed.
    """

    def __init__(
        self,
        path: str | Path,
        source_id: str = "",
        fps: float | None = None,
        realtime: bool = False,
        stream: str = "image",
    ) -> None:
        self.source_id = source_id or Path(path).stem
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise InvalidInputError(f"cannot open {path}")
        rate = fps or self._capture.get(cv2.CAP_PROP_FPS)
        if not rate or not 0 < rate < 10_000:
            raise InvalidInputError(f"{path} states no frame rate; set fps")
        self._period_ns = 1e9 / rate
        self._expected = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._stream, self._realtime = stream, realtime
        self._next, self._began, self.skipped = 0, 0.0, 0

    def read(self) -> Observation | None:
        """The next frame; a file that ends early is an error, not an end."""
        if self._realtime:
            self._keep_pace()
        ok, pixels = self._capture.read()
        if not ok:
            if self._next < self._expected - 1:  # containers are often off by one
                raise DependencyFailureError(
                    f"{self.source_id}: unreadable after frame {self._next} of {self._expected}"
                )
            return None
        t = Timestamp(round(self._next * self._period_ns), Clock.MEDIA)
        image = Stream(StreamKind.IMAGE, t, cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        self._next += 1
        return Observation(self.source_id, self._next - 1, t, {self._stream: image})

    def _keep_pace(self) -> None:
        now = time.monotonic()
        self._began = self._began or now
        due = self._began + self._next * self._period_ns / 1e9
        if due > now:
            time.sleep(due - now)
        while now - due > self._period_ns / 1e9 and self._capture.grab():
            self._next, self.skipped = self._next + 1, self.skipped + 1
            due += self._period_ns / 1e9

    def close(self) -> None:
        """Release the file."""
        self._capture.release()


class SampleReader:
    """Observations of a stored sample: one video, or images in the order of the sample."""

    def __init__(self, store: FileStore, stream: str = "image") -> None:
        self._store, self._stream = store, stream

    def read(self, sample: Sample) -> Iterator[Observation]:
        """Every frame; ``source_id`` is the ``sample_id``."""
        paths = [self._store.path(file) for file in sample.files]
        if all(path.suffix.lower() in IMAGES for path in paths):
            for seq, path in enumerate(paths):
                image = decode_image(path.read_bytes())
                yield Observation(sample.sample_id, seq, image.t, {self._stream: image})
            return
        if len(paths) != 1:
            raise InvalidInputError(f"{sample.sample_id}: one video or only images")
        source = VideoSource(paths[0], sample.sample_id, stream=self._stream)
        try:
            while (observation := source.read()) is not None:
                yield observation
        finally:
            source.close()
