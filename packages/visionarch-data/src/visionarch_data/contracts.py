"""Data-engine contracts shared with training (ADR-0001 §4): immutable, validated, versioned.

Training may import this module and nothing else of ``visionarch_data`` (D-042).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import PurePosixPath
from typing import Any, ClassVar, Literal, get_args

from visionarch.core.errors import ContractViolation

Tier = Literal["A", "B"]
Consent = Literal["yes", "no", "not_required"]

_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, kw_only=True)
class MediaInfo:
    """What a probe of the media file found.

    Attributes:
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frame rate reported by the container.
        frames: Frame count reported by the container.
    """

    width: int
    height: int
    fps: float
    frames: int

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1 or self.fps <= 0 or self.frames < 1:
            raise ContractViolation(f"invalid media info: {self}")

    @property
    def duration_s(self) -> float:
        """Duration in seconds."""
        return self.frames / self.fps

    def to_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {"width": self.width, "height": self.height, "fps": self.fps, "frames": self.frames}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MediaInfo:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fps=float(data["fps"]),
            frames=int(data["frames"]),
        )


@dataclass(frozen=True, kw_only=True)
class ClipEntry:
    """One media file of a project (DATA_POLICY §3).

    Attributes:
        id: Stable identifier, e.g. ``volley-a-0001``.
        tier: ``A`` (publishable) or ``B`` (private research).
        source: Where it came from (URL, dataset name, or ``self-recorded``).
        license: SPDX identifier or license name.
        license_notes: Extra terms (attribution, academic-only conditions).
        sha256: Hash of the stored file.
        path: POSIX path relative to ``$VISIONARCH_DATA``.
        media: Probed media facts.
        consent: For tier-A footage of people: consent recorded.
        added: ISO date the entry was added.
    """

    id: str
    tier: Tier
    source: str
    license: str
    sha256: str
    path: str
    media: MediaInfo
    consent: Consent
    added: str
    license_notes: str = ""

    def __post_init__(self) -> None:
        where = f"clip {self.id!r}"
        if not _ID.match(self.id):
            raise ContractViolation(f"{where}: id must be lowercase letters, digits, and hyphens")
        if self.tier not in get_args(Tier):
            raise ContractViolation(f"{where}: tier must be A or B, got {self.tier!r}")
        if self.consent not in get_args(Consent):
            raise ContractViolation(f"{where}: consent must be one of {get_args(Consent)}")
        if self.tier == "A" and self.consent == "no":
            raise ContractViolation(
                f"{where}: tier-A footage needs recorded consent (DATA_POLICY); use tier B or "
                "record consent first"
            )
        if not self.source or not self.license:
            raise ContractViolation(f"{where}: source and license are required")
        if not _HEX64.match(self.sha256):
            raise ContractViolation(f"{where}: sha256 must be 64 lowercase hex digits")
        path = PurePosixPath(self.path)
        if not self.path or path.is_absolute() or ".." in path.parts or "\\" in self.path:
            raise ContractViolation(f"{where}: path must be relative to the data root (POSIX)")
        try:
            date.fromisoformat(self.added)
        except ValueError:
            raise ContractViolation(f"{where}: added must be an ISO date") from None

    def to_dict(self) -> dict[str, Any]:
        """Serialize in DATA_POLICY field order."""
        return {
            "id": self.id,
            "tier": self.tier,
            "source": self.source,
            "license": self.license,
            "license_notes": self.license_notes,
            "sha256": self.sha256,
            "path": self.path,
            "media": self.media.to_dict(),
            "consent": self.consent,
            "added": self.added,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClipEntry:
        """Rebuild from :meth:`to_dict` output."""
        return cls(
            id=str(data["id"]),
            tier=data["tier"],
            source=str(data["source"]),
            license=str(data["license"]),
            license_notes=str(data.get("license_notes", "")),
            sha256=str(data["sha256"]),
            path=str(data["path"]),
            media=MediaInfo.from_dict(data["media"]),
            consent=data["consent"],
            added=str(data["added"]),
        )


@dataclass(frozen=True, kw_only=True)
class ClipManifest:
    """All registered clips of one project; ids and hashes are unique.

    Attributes:
        project: Project name (``projects/<name>``).
        clips: Entries in registration order.
    """

    schema_version: ClassVar[int] = 1

    project: str
    clips: tuple[ClipEntry, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not _ID.match(self.project.replace("_", "-")):
            raise ContractViolation(f"invalid project name {self.project!r}")
        for attribute in ("id", "sha256", "path"):
            values = [getattr(c, attribute) for c in self.clips]
            duplicates = sorted({v for v in values if values.count(v) > 1})
            if duplicates:
                raise ContractViolation(
                    f"manifest {self.project!r}: duplicate {attribute} {duplicates}"
                )

    def by_id(self, clip_id: str) -> ClipEntry:
        """The entry with ``clip_id``.

        Raises:
            ContractViolation: If there is none.
        """
        for clip in self.clips:
            if clip.id == clip_id:
                return clip
        raise ContractViolation(f"manifest {self.project!r} has no clip {clip_id!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize, including the schema version."""
        return {
            "schema_version": self.schema_version,
            "project": self.project,
            "clips": [c.to_dict() for c in self.clips],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClipManifest:
        """Rebuild from :meth:`to_dict` output.

        Raises:
            ContractViolation: On an unknown schema version or invalid content.
        """
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(
                f"clip manifest schema {data.get('schema_version')!r}, "
                f"expected {cls.schema_version}"
            )
        try:
            clips = tuple(ClipEntry.from_dict(c) for c in data.get("clips") or ())
            return cls(project=str(data["project"]), clips=clips)
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractViolation(f"invalid clip manifest: {exc!r}") from None
