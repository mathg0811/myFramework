"""Reads annotations in the COCO detection format."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visionarch.shared.types import Head, Label


@dataclass(frozen=True, slots=True)
class ImportedSample:
    """One image with its labels."""

    sample_id: str
    uris: tuple[str, ...]
    labels: tuple[Label, ...]


class CocoFiles:
    """Images of one annotation file. Classes are numbered in the order of the category ids."""

    def __init__(
        self, annotations: str, images: str, head: str, origin: str, limit: int | None = None
    ) -> None:
        self._annotations, self._images = Path(annotations), Path(images)
        self._head, self._origin, self._limit = head, origin, limit

    def read(self) -> Iterator[ImportedSample]:
        """In the order of the file; an image without objects has an empty label."""
        content = json.loads(self._annotations.read_text(encoding="utf-8"))
        kinds = {c["id"]: i for i, c in enumerate(sorted(content["categories"], key=_number))}
        rows: dict[int, list[dict[str, object]]] = {}
        for row in content["annotations"]:
            rows.setdefault(row["image_id"], []).append(row)
        for image in content["images"][: self._limit]:
            found = rows.get(image["id"], [])
            boxes = np.array([row["bbox"] for row in found], np.float64).reshape(-1, 4)
            boxes[:, 2:] += boxes[:, :2]
            arrays = {
                "xyxy_px": boxes,
                "score": np.ones(len(found)),
                "class_id": np.array([kinds[row["category_id"]] for row in found], np.int64),
                "area": np.array([row["area"] for row in found], np.float64),
                "crowd": np.array([row.get("iscrowd", 0) for row in found], np.int64),
            }
            sample_id = Path(image["file_name"]).stem
            label = Label(sample_id, 0, self._head, Head("boxes", arrays), self._origin)
            yield ImportedSample(sample_id, (str(self._images / image["file_name"]),), (label,))


def _number(category: dict[str, int]) -> int:
    return category["id"]
