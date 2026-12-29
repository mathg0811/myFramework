"""The images of a COCO annotations file as observations (evaluation input). OpenCV adapter (DP-6).

Observations are independent images, not a video: timestamps are one second apart on a clock named
after the dataset, so temporal guardrails (which ignore history older than a fraction of a second)
never relate two images.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from visionarch.adapters.io.data_paths import resolve_data_path
from visionarch.shared.core.errors import ConfigError, SourceError
from visionarch.shared.core.io import SOURCES, SourceInfo
from visionarch.shared.core.observation import Image, Observation
from visionarch.shared.core.types import Timestamp

_SECOND_NS = 1_000_000_000


class CocoImagesSource:
    """Reads the images listed in a COCO annotations file, in ascending image id.

    Args:
        annotations: COCO JSON file (local path or ``data://``).
        image_root: Directory the ``file_name`` entries are relative to; default: the parent of the
            directory holding the annotations file (the layout ``visionarch-data export`` writes).
        stream: Image stream name.
        source_id: Source id; defaults to the annotations file stem.
        limit: Read at most this many images (quick checks).
    """

    def __init__(
        self,
        annotations: str,
        *,
        image_root: str | None = None,
        stream: str = "cam0",
        source_id: str | None = None,
        limit: int | None = None,
    ) -> None:
        file = resolve_data_path(annotations)
        try:
            data: Any = json.loads(file.read_text(encoding="utf-8"))
            images = sorted(data["images"], key=lambda image: int(image["id"]))
            entries = [(int(i["id"]), str(i["file_name"])) for i in images]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigError(f"cannot read COCO images from {file}: {exc!r}") from exc
        if limit is not None:
            if limit < 1:
                raise ConfigError("coco_images.limit must be >= 1")
            entries = entries[:limit]
        self._root = resolve_data_path(image_root) if image_root else file.parent.parent
        self._entries = entries
        self._stream = stream
        self._position = 0
        self._opened = False
        self.info = SourceInfo(
            source_id=source_id or file.stem,
            streams={stream: Image},
            nominal_rate_hz=None,
            length=len(entries),
        )

    def open(self) -> None:
        """Start at the first image."""
        self._position = 0
        self._opened = True

    def read(self) -> Observation | None:
        """Next image, or ``None`` after the last one.

        Raises:
            SourceError: If an image is missing or cannot be decoded (that image is skipped).
        """
        if not self._opened:
            raise SourceError("coco_images read before open")
        if self._position >= len(self._entries):
            return None
        index = self._position
        self._position += 1
        image_id, name = self._entries[index]
        path = self._root / Path(name)
        pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if pixels is None:
            raise SourceError(f"cannot read image {path} (id {image_id})")
        t = Timestamp(index * _SECOND_NS, self.info.source_id)
        return Observation(
            obs_id=image_id,
            source_id=self.info.source_id,
            t=t,
            streams={
                self._stream: Image(
                    t=t, pixels=np.ascontiguousarray(pixels, dtype=np.uint8), color="bgr"
                )
            },
        )

    def close(self) -> None:
        """Nothing to release."""
        self._opened = False


SOURCES.add("coco_images", CocoImagesSource)
