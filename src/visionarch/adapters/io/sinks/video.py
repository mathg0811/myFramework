"""Video sink: renders records onto video — over the source frames or as skeletons only.

OpenCV is imported only here and in the video source (DP-6). ``mode: skeleton`` draws on a black
canvas and never writes source pixels: the form in which tier-B footage may be published
(``docs/DATA_POLICY.md``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.guard import VerdictLevel
from visionarch.shared.core.io import SINKS, ResultRecord
from visionarch.shared.core.results import DetectionsResult, KeypointsResult
from visionarch.shared.core.skeletons import SKELETONS, Skeleton

_CODECS = {".mp4": "mp4v", ".avi": "MJPG"}
# BGR colours: left side orange, right side blue, centre green (left/right swaps stand out)
_LEFT, _RIGHT, _CENTRE = (0, 140, 255), (255, 120, 0), (80, 200, 80)
_BOX, _TEXT = (200, 200, 200), (255, 255, 255)
_LEVEL_COLOURS = {VerdictLevel.FLAGGED: (0, 200, 255), VerdictLevel.REJECTED: (0, 0, 255)}


class VideoSink:
    """Writes one video frame per record.

    Args:
        path: Output file (``.mp4`` or ``.avi``); parent directories are created.
        mode: ``overlay`` draws on the source frame; ``skeleton`` draws on a black canvas.
        stream: Image stream to draw on (and whose size the video takes).
        fps: Frame rate of the written video.
        keypoint_threshold: Hide keypoints scoring below this.
        boxes: Draw detection and instance boxes.
        verdicts: Show flagged / rejected guardrail verdicts as a banner.
    """

    def __init__(
        self,
        path: str,
        *,
        mode: Literal["overlay", "skeleton"] = "overlay",
        stream: str = "cam0",
        fps: float = 25.0,
        keypoint_threshold: float = 0.3,
        boxes: bool = True,
        verdicts: bool = True,
    ) -> None:
        file = Path(path)
        codec = _CODECS.get(file.suffix.lower())
        if codec is None:
            raise ConfigError(
                f"video sink: unsupported extension {file.suffix!r}; use {list(_CODECS)}"
            )
        if mode not in ("overlay", "skeleton"):
            raise ConfigError(f"video sink: mode must be 'overlay' or 'skeleton', got {mode!r}")
        if fps <= 0 or not 0 <= keypoint_threshold <= 1:
            raise ConfigError("video sink: fps must be > 0 and keypoint_threshold in [0, 1]")
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        except OSError as exc:
            raise ConfigError(f"cannot write video to {file}: {exc}") from exc
        self.path = file
        self._codec = codec
        self._mode = mode
        self._stream = stream
        self._fps = fps
        self._threshold = keypoint_threshold
        self._boxes = boxes
        self._verdicts = verdicts
        self._writer: Any = None
        self._size: tuple[int, int] | None = None
        self.written = 0

    def write(self, record: ResultRecord) -> None:
        """Render and append one frame."""
        if record.observation is None:
            raise ContractViolation("video sink needs records that carry their observation")
        frame = self._canvas(record)
        for result in record.predictions.values():
            if isinstance(result, KeypointsResult) and result.stream == self._stream:
                self._draw_keypoints(frame, result)
            elif isinstance(result, DetectionsResult) and result.stream == self._stream:
                self._draw_detections(frame, result)
        if self._verdicts:
            self._draw_verdicts(frame, record)
        self._writer_for(frame).write(frame)
        self.written += 1

    def flush(self) -> None:
        """Frames are handed to the encoder as they come."""

    def close(self) -> None:
        """Finish the file; closing twice is harmless."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    # ------------------------------------------------------------------ drawing

    def _canvas(self, record: ResultRecord) -> NDArray[np.uint8]:
        assert record.observation is not None
        image = record.observation.image(self._stream)
        pixels = image.pixels
        height, width = pixels.shape[:2]
        if self._mode == "skeleton":
            return np.zeros((height, width, 3), np.uint8)
        if image.color == "gray":
            return np.ascontiguousarray(cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR))
        if image.color == "rgb":
            return np.ascontiguousarray(pixels[..., ::-1])
        return pixels.copy()

    def _draw_detections(self, frame: NDArray[np.uint8], result: DetectionsResult) -> None:
        if not self._boxes:
            return
        for box, score, class_id in zip(result.boxes, result.scores, result.class_ids, strict=True):
            label = result.labels.get(int(class_id), str(int(class_id)))
            _box(frame, box, _BOX, f"{label} {score:.2f}")

    def _draw_keypoints(self, frame: NDArray[np.uint8], result: KeypointsResult) -> None:
        skeleton = SKELETONS.get(result.skeleton)
        shown = result.valid & (result.point_scores >= self._threshold)
        for i in range(len(result)):
            if self._boxes:
                _box(frame, result.boxes[i], _BOX, None)
            points = np.round(result.points[i]).astype(np.int32)
            for a, b in skeleton.edges:
                if shown[i, a] and shown[i, b]:
                    colour = _side_colour(skeleton, a, b)
                    cv2.line(frame, _pt(points[a]), _pt(points[b]), colour, 2, cv2.LINE_AA)
            for k in np.flatnonzero(shown[i]):
                cv2.circle(
                    frame,
                    _pt(points[k]),
                    3,
                    _side_colour(skeleton, int(k), int(k)),
                    -1,
                    cv2.LINE_AA,
                )

    def _draw_verdicts(self, frame: NDArray[np.uint8], record: ResultRecord) -> None:
        y = 22
        for verdict in record.verdicts:
            if verdict.level is VerdictLevel.PASS:
                continue
            reasons = "; ".join(verdict.reasons)
            text = f"{verdict.level} {verdict.rule_id} [{verdict.output}]: {reasons}"
            cv2.putText(
                frame, text[:120], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                _LEVEL_COLOURS[verdict.level], 1, cv2.LINE_AA,
            )  # fmt: skip
            y += 20

    def _writer_for(self, frame: NDArray[np.uint8]) -> Any:
        height, width = frame.shape[:2]
        if self._writer is None:
            fourcc = cv2.VideoWriter.fourcc(*self._codec)
            writer = cv2.VideoWriter(str(self.path), fourcc, self._fps, (width, height))
            if not writer.isOpened():  # pragma: no cover - codec missing from the OpenCV build
                raise ConfigError(f"cannot encode {self.path} with codec {self._codec}")
            self._writer, self._size = writer, (width, height)
        elif self._size != (width, height):
            raise ContractViolation(
                f"video sink: frame size changed from {self._size} to {(width, height)}"
            )
        return self._writer


def _side_colour(skeleton: Skeleton, a: int, b: int) -> tuple[int, int, int]:
    names = (skeleton.keypoints[a], skeleton.keypoints[b])
    if all(n.startswith("left") for n in names):
        return _LEFT
    if all(n.startswith("right") for n in names):
        return _RIGHT
    return _CENTRE


def _pt(point: NDArray[np.int32]) -> tuple[int, int]:
    return int(point[0]), int(point[1])


def _box(
    frame: NDArray[np.uint8],
    box: NDArray[np.float32],
    colour: tuple[int, int, int],
    text: str | None,
) -> None:
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 1, cv2.LINE_AA)
    if text:
        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            _TEXT,
            1,
            cv2.LINE_AA,
        )


SINKS.add("video", VideoSink)
