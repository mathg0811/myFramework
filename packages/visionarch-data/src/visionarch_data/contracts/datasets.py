"""Dataset versions: what a training or evaluation run was built from (ADR-0001 §4).

A version is small (ids, splits, hashes) and committed under ``projects/<name>/data/datasets/``;
the annotations and media it points to stay under ``$VISIONARCH_DATA`` (DATA_POLICY §2).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Literal, get_args

from visionarch.shared.core.errors import ContractViolation

Split = Literal["train", "val", "eval"]
SPLITS: tuple[Split, ...] = get_args(Split)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


@dataclass(frozen=True, kw_only=True, eq=False)
class DatasetVersion:
    """A reproducible dataset: clip splits plus the hashes of everything it was built from.

    Attributes:
        name: Dataset name, e.g. ``volleyball-pose``.
        version: Version number (increments; the eval split is frozen across versions).
        project: Project the clips belong to.
        skeleton: Skeleton of every annotation.
        splits: Clip id → split. Splits are per clip, so frames of one clip never leak across.
        clips_sha256: Clip id → media hash at build time (from the clip manifest).
        sources: Annotation set name → content hash, in merge priority order.
        frames: Split → number of annotated frames.
        split_sha256: Split → content hash of its merged annotations (``eval`` is the frozen one).
    """

    schema_version: ClassVar[int] = 1

    name: str
    version: int
    project: str
    skeleton: str
    splits: Mapping[str, Split]
    clips_sha256: Mapping[str, str]
    sources: Mapping[str, str]
    frames: Mapping[Split, int] = field(default_factory=dict)
    split_sha256: Mapping[Split, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        where = f"dataset {self.name!r} v{self.version}"
        if not _NAME.match(self.name) or self.version < 1:
            raise ContractViolation(f"{where}: invalid name or version")
        if not self.splits:
            raise ContractViolation(f"{where}: has no clips")
        if set(self.splits.values()) - set(SPLITS):
            raise ContractViolation(f"{where}: splits must be {SPLITS}")
        if set(self.clips_sha256) != set(self.splits):
            raise ContractViolation(f"{where}: every clip needs exactly one media hash")
        hashes = [*self.clips_sha256.values(), *self.sources.values(), *self.split_sha256.values()]
        if not all(_HEX64.match(h) for h in hashes):
            raise ContractViolation(f"{where}: hashes must be 64 lowercase hex digits")
        if set(self.frames) - set(SPLITS) or set(self.split_sha256) - set(SPLITS):
            raise ContractViolation(f"{where}: unknown split in frames or split hashes")
        for attribute in ("splits", "clips_sha256", "sources", "frames", "split_sha256"):
            value = dict(getattr(self, attribute))
            if attribute in ("splits", "clips_sha256"):
                value = dict(sorted(value.items()))
            object.__setattr__(self, attribute, MappingProxyType(value))

    def clips(self, split: Split) -> list[str]:
        """Clip ids of one split, sorted."""
        return sorted(c for c, s in self.splits.items() if s == split)

    def to_dict(self) -> dict[str, Any]:
        """Serialize, including the schema version."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "version": self.version,
            "project": self.project,
            "skeleton": self.skeleton,
            "frames": dict(self.frames),
            "split_sha256": dict(self.split_sha256),
            "sources": dict(self.sources),
            "splits": dict(self.splits),
            "clips_sha256": dict(self.clips_sha256),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetVersion:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: On an unknown schema version or invalid content.
        """
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(
                f"dataset version schema {data.get('schema_version')!r}, "
                f"expected {cls.schema_version}"
            )
        try:
            return cls(
                name=str(data["name"]),
                version=int(data["version"]),
                project=str(data["project"]),
                skeleton=str(data["skeleton"]),
                splits=dict(data["splits"]),
                clips_sha256=dict(data["clips_sha256"]),
                sources=dict(data.get("sources") or {}),
                frames=dict(data.get("frames") or {}),
                split_sha256=dict(data.get("split_sha256") or {}),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractViolation(f"invalid dataset version: {exc!r}") from None
