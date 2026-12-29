"""Video with the boxes of every step, for people to look at."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from visionarch.shared.errors import DependencyUnavailableError
from visionarch.shared.types import Array, Event, Head, StepRecord

COLOURS = ((40, 200, 40), (40, 120, 255), (255, 120, 40), (200, 40, 200), (0, 200, 200))


class OverlaySink:
    """Draws every head of boxes; the best state wins, so a tracked box shows its number."""

    def __init__(self, path: str, fps: float = 25.0, stream: str = "image") -> None:
        self._path, self._fps, self._stream = path, fps, stream
        self._writer: cv2.VideoWriter | None = None

    def write(self, record: StepRecord) -> None:
        """Add one frame."""
        image = np.asarray(record.step.observation.streams[self._stream].data)
        frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        heads = dict(record.step.prediction.heads) if record.step.prediction else {}
        if record.decision.state is not None:
            heads |= record.decision.state.values
        for head in heads.values():
            if head.kind == "boxes" and ("track_id" in head.arrays or len(heads) == 1):
                draw_boxes(frame, head)
        text = f"{record.step.observation.seq} {record.step.status}"
        cv2.putText(frame, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if self._writer is None:
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            code = cv2.VideoWriter.fourcc(*"mp4v")
            size = (frame.shape[1], frame.shape[0])
            self._writer = cv2.VideoWriter(self._path, code, self._fps, size)
            if not self._writer.isOpened():
                raise DependencyUnavailableError(f"cannot write {self._path}")
        self._writer.write(frame)

    def close(self, events: tuple[Event, ...]) -> None:
        """Finish the file."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def draw_boxes(frame: Array, head: Head) -> None:
    """Rectangles with label, score, and track number, drawn into a BGR image."""
    tracks = head.arrays.get("track_id")
    for i, box in enumerate(head.arrays["xyxy_px"]):
        kind = int(head.arrays["class_id"][i])
        name = head.labels[kind] if kind < len(head.labels) else str(kind)
        text = f"{name} {head.arrays['score'][i]:.2f}"
        text += f" #{tracks[i]}" if tracks is not None else ""
        x1, y1, x2, y2 = (round(float(value)) for value in box)
        colour = COLOURS[kind % len(COLOURS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 1)
        cv2.putText(frame, text, (x1, max(y1 - 3, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, colour, 1)
