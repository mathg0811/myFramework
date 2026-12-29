"""Write a dataset version as COCO keypoints files (ADR-0001 ``export``).

Layout under the output directory (keep it under ``$VISIONARCH_DATA``; it contains source frames)::

    annotations/person_keypoints_<split>.json
    images/<split>/<clip_id>_<frame:06d>.jpg
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.skeletons import SKELETONS
from visionarch_data.contracts import (
    SPLITS,
    AnnotationSet,
    ClipManifest,
    DatasetVersion,
    FrameAnnotation,
)
from visionarch_data.contracts.annotations import frames_sha256
from visionarch_data.media import read_frames, write_jpeg

FrameReader = Callable[[Path, Sequence[int]], Iterator[tuple[int, NDArray[np.uint8]]]]


def export_coco(
    dataset: DatasetVersion,
    merged: AnnotationSet,
    manifest: ClipManifest,
    *,
    data_root: Path,
    out_dir: Path,
    reader: FrameReader = read_frames,
    writer: Callable[[Path, NDArray[np.uint8]], None] = write_jpeg,
) -> dict[str, Path]:
    """Write one COCO keypoints file per non-empty split plus its frame images.

    Returns:
        Split → path of its annotation file.

    Raises:
        ConfigError: If the merged annotations do not belong to ``dataset``, or media is missing.
    """
    _check_matches(dataset, merged)
    skeleton = SKELETONS.get(dataset.skeleton)
    category = {
        "id": 1,
        "name": "person",
        "supercategory": "person",
        "keypoints": list(skeleton.keypoints),
        "skeleton": [[a + 1, b + 1] for a, b in skeleton.edges],
    }
    written: dict[str, Path] = {}
    for split in SPLITS:
        frames = [f for f in merged.frames if dataset.splits.get(f.clip_id) == split]
        if not frames:
            continue
        images, annotations = _write_split(
            split, frames, manifest, data_root, out_dir, reader, writer
        )
        document = {
            "info": {
                "description": f"{dataset.name} v{dataset.version} ({split})",
                "version": str(dataset.version),
                "split_sha256": dataset.split_sha256.get(split, ""),
            },
            "images": images,
            "annotations": annotations,
            "categories": [category],
        }
        path = out_dir / "annotations" / f"person_keypoints_{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        written[split] = path
    return written


def _write_split(
    split: str,
    frames: list[FrameAnnotation],
    manifest: ClipManifest,
    data_root: Path,
    out_dir: Path,
    reader: FrameReader,
    writer: Callable[[Path, NDArray[np.uint8]], None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    by_clip: dict[str, list[FrameAnnotation]] = {}
    for frame in frames:
        by_clip.setdefault(frame.clip_id, []).append(frame)
    for clip_id, clip_frames in sorted(by_clip.items()):
        clip = manifest.by_id(clip_id)
        media = data_root.joinpath(*clip.path.split("/"))
        if not media.is_file():
            raise ConfigError(f"{clip_id}: media missing at {media}")
        wanted = {f.frame: f for f in clip_frames}
        found = set()
        for index, pixels in reader(media, sorted(wanted)):
            found.add(index)
            image_id = len(images) + 1
            name = f"images/{split}/{clip_id}_{index:06d}.jpg"
            writer(out_dir / name, pixels)
            images.append(
                {
                    "id": image_id,
                    "file_name": name,
                    "width": int(pixels.shape[1]),
                    "height": int(pixels.shape[0]),
                    "clip_id": clip_id,
                    "frame": index,
                }
            )
            for instance in wanted[index].instances:
                annotations.append(_annotation(len(annotations) + 1, image_id, instance))
        missing = sorted(set(wanted) - found)
        if missing:
            raise ConfigError(f"{clip_id}: frames {missing[:5]} could not be read from {media}")
    return images, annotations


def _annotation(annotation_id: int, image_id: int, instance: Any) -> dict[str, Any]:
    x1, y1, x2, y2 = (float(v) for v in instance.box)
    keypoints: list[float] = []
    for (x, y), v in zip(instance.points.tolist(), instance.visibility.tolist(), strict=True):
        keypoints += [round(x, 2), round(y, 2), int(v)] if v else [0.0, 0.0, 0]
    return {
        "id": annotation_id,
        "image_id": image_id,
        "category_id": 1,
        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
        "area": round((x2 - x1) * (y2 - y1), 2),
        "iscrowd": 0,
        "keypoints": keypoints,
        "num_keypoints": int((instance.visibility > 0).sum()),
    }


def _check_matches(dataset: DatasetVersion, merged: AnnotationSet) -> None:
    """The merged annotations must be exactly the ones the dataset version hashed."""
    if {f.clip_id for f in merged.frames} - set(dataset.splits):
        raise ConfigError("the merged annotations contain clips outside the dataset version")
    for split in SPLITS:
        frames = [f for f in merged.frames if dataset.splits.get(f.clip_id) == split]
        if frames_sha256(frames) != dataset.split_sha256.get(split):
            raise ConfigError(
                f"the merged annotations do not match {dataset.name} v{dataset.version} ({split}); "
                "export the merged file written by the same curate run"
            )
