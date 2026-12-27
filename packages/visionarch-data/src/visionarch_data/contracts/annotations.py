"""Pose annotations of video frames, from a teacher model or a human (ADR-0001 §4).

Visibility follows COCO: 0 unlabelled (coordinates meaningless), 1 labelled but occluded, 2 visible.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, get_args

import numpy as np
from numpy.typing import NDArray

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch.shared.core.skeletons import SKELETONS

SourceKind = Literal["teacher", "human", "merged"]
_PROVENANCE = re.compile(r"^(teacher|human):\S+$")


def _readonly(array: NDArray[Any]) -> NDArray[Any]:
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, kw_only=True, eq=False)
class PoseInstance:
    """One annotated person.

    Attributes:
        box: ``(4,)`` ``x1, y1, x2, y2`` pixels.
        points: ``(K, 2)`` pixels; meaningless where ``visibility == 0``.
        visibility: ``(K,)`` int8 in ``{0, 1, 2}`` (COCO).
        score: Teacher confidence; ``None`` for human annotations.
    """

    box: NDArray[np.float32]
    points: NDArray[np.float32]
    visibility: NDArray[np.int8]
    score: float | None = None

    def __post_init__(self) -> None:
        box = np.asarray(self.box, np.float32)
        points = np.asarray(self.points, np.float32)
        visibility = np.asarray(self.visibility, np.int8)
        if box.shape != (4,) or not np.isfinite(box).all() or box[2] < box[0] or box[3] < box[1]:
            raise ContractViolation(f"pose instance: invalid box {box.tolist()}")
        if points.ndim != 2 or points.shape[1] != 2 or visibility.shape != (points.shape[0],):
            raise ContractViolation("pose instance: points must be (K, 2) and visibility (K,)")
        if not np.isin(visibility, (0, 1, 2)).all():
            raise ContractViolation("pose instance: visibility must be 0, 1, or 2")
        if not np.isfinite(points[visibility > 0]).all():
            raise ContractViolation("pose instance: labelled keypoints must be finite")
        if self.score is not None and not 0 <= self.score <= 1:
            raise ContractViolation(f"pose instance: score {self.score} outside [0, 1]")
        object.__setattr__(self, "box", _readonly(box))
        object.__setattr__(self, "points", _readonly(np.where(visibility[:, None] > 0, points, 0)))
        object.__setattr__(self, "visibility", _readonly(visibility))

    @property
    def num_keypoints(self) -> int:
        """K."""
        return int(self.points.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize (coordinates rounded to 0.01 px, enough for annotation and stable hashes)."""
        data: dict[str, Any] = {
            "box": np.round(self.box.astype(np.float64), 2).tolist(),
            "points": np.round(self.points.astype(np.float64), 2).tolist(),
            "visibility": self.visibility.tolist(),
        }
        if self.score is not None:
            data["score"] = round(float(self.score), 4)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoseInstance:
        """Rebuild from :meth:`to_dict` output."""
        score = data.get("score")
        return cls(
            box=np.asarray(data["box"], np.float32),
            points=np.asarray(data["points"], np.float32).reshape(-1, 2),
            visibility=np.asarray(data["visibility"], np.int8),
            score=None if score is None else float(score),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class FrameAnnotation:
    """All annotated people of one frame of one clip.

    Attributes:
        clip_id: Id in the project's clip manifest.
        frame: Frame index in the clip.
        skeleton: Registered skeleton of every instance.
        instances: Annotated people (may be empty: "no person here" is information too).
        provenance: ``teacher:<model_id>`` or ``human:<annotator>``.
    """

    clip_id: str
    frame: int
    skeleton: str
    instances: tuple[PoseInstance, ...]
    provenance: str

    def __post_init__(self) -> None:
        where = f"annotation {self.clip_id}#{self.frame}"
        if self.frame < 0 or not self.clip_id:
            raise ContractViolation(f"{where}: needs a clip id and a frame index >= 0")
        try:
            k = SKELETONS.get(self.skeleton).num_keypoints
        except ConfigError as exc:
            raise ContractViolation(f"{where}: {exc}") from None
        if any(instance.num_keypoints != k for instance in self.instances):
            raise ContractViolation(
                f"{where}: every instance needs {k} keypoints ({self.skeleton})"
            )
        if not _PROVENANCE.match(self.provenance):
            raise ContractViolation(f"{where}: provenance must be teacher:<id> or human:<id>")

    @property
    def key(self) -> tuple[str, int]:
        """``(clip_id, frame)``."""
        return self.clip_id, self.frame

    @property
    def source(self) -> Literal["teacher", "human"]:
        """``teacher`` or ``human``."""
        kind = self.provenance.split(":", 1)[0]
        return "human" if kind == "human" else "teacher"

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "clip_id": self.clip_id,
            "frame": self.frame,
            "skeleton": self.skeleton,
            "provenance": self.provenance,
            "instances": [i.to_dict() for i in self.instances],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameAnnotation:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            clip_id=str(data["clip_id"]),
            frame=int(data["frame"]),
            skeleton=str(data["skeleton"]),
            provenance=str(data["provenance"]),
            instances=tuple(PoseInstance.from_dict(i) for i in data["instances"]),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class AnnotationSet:
    """Frame annotations from one source and run; at most one annotation per frame.

    Attributes:
        name: Set name, e.g. ``teacher-rtmpose-x-2026-12``.
        source: ``teacher`` or ``human`` (every frame's provenance must agree), or ``merged``
            for the curated union of several sets.
        frames: Annotations, sorted by ``(clip_id, frame)`` at construction.
        config_sha256: Hash of the pipeline config that produced a teacher set (reproducibility).
    """

    schema_version: ClassVar[int] = 1

    name: str
    source: SourceKind
    frames: tuple[FrameAnnotation, ...]
    config_sha256: str = ""

    def __post_init__(self) -> None:
        if self.source not in get_args(SourceKind):
            raise ContractViolation(f"annotation set {self.name!r}: unknown source {self.source!r}")
        keys = [f.key for f in self.frames]
        if len(set(keys)) != len(keys):
            raise ContractViolation(f"annotation set {self.name!r}: a frame is annotated twice")
        if self.source != "merged" and any(f.source != self.source for f in self.frames):
            raise ContractViolation(
                f"annotation set {self.name!r}: every frame must come from the {self.source}"
            )
        object.__setattr__(self, "frames", tuple(sorted(self.frames, key=lambda f: f.key)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize, including the schema version."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "source": self.source,
            "config_sha256": self.config_sha256,
            "frames": [f.to_dict() for f in self.frames],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnnotationSet:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: On an unknown schema version or invalid content.
        """
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(
                f"annotation set schema {data.get('schema_version')!r}, "
                f"expected {cls.schema_version}"
            )
        try:
            return cls(
                name=str(data["name"]),
                source=data["source"],
                config_sha256=str(data.get("config_sha256", "")),
                frames=tuple(FrameAnnotation.from_dict(f) for f in data["frames"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractViolation(f"invalid annotation set: {exc!r}") from None

    def content_sha256(self) -> str:
        """Hash of the canonical JSON of the frames (independent of name and file layout)."""
        return frames_sha256(self.frames)


def frames_sha256(frames: tuple[FrameAnnotation, ...] | list[FrameAnnotation]) -> str:
    """Hash of the canonical JSON of ``frames``, in ``(clip_id, frame)`` order."""
    canonical = json.dumps(
        [f.to_dict() for f in sorted(frames, key=lambda f: f.key)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
