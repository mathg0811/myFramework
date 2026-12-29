"""Model-artifact contract: the only thing training and inference share (principles P5, P6).

A manifest names a model, where its files come from, how to verify them (SHA-256), which file the
backend loads, under which license, and the preprocessing metadata a task adapter needs. Model files
never live in git.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from visionarch.shared.core.errors import ContractViolation

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


@dataclass(frozen=True, kw_only=True)
class ModelFile:
    """One file of a model in the local store.

    Attributes:
        path: Path inside the model's store directory (POSIX separators).
        url: Where to download it (or the archive that contains it), or
            ``derive://<transform>/<model>`` to build it locally from another model's entry file.
        sha256: Expected hash of the stored file; ``None`` means trust-on-first-use (recorded at
            fetch, to be pinned in the manifest).
        archive_member: Glob of the member to extract when ``url`` points to a zip archive.
    """

    path: str
    url: str
    sha256: str | None = None
    archive_member: str | None = None

    def __post_init__(self) -> None:
        if not self.path or self.path.startswith(("/", "\\")) or ".." in self.path.split("/"):
            raise ContractViolation(
                f"model file path must be relative and inside the store: {self.path!r}"
            )
        if not self.url:
            raise ContractViolation(f"model file {self.path!r} needs a url")
        if self.sha256 is not None and not _HEX64.match(self.sha256):
            raise ContractViolation(
                f"model file {self.path!r}: sha256 must be 64 lowercase hex digits"
            )


@dataclass(frozen=True, kw_only=True)
class ModelManifest:
    """A versioned description of a pretrained or trained model (DP-9).

    Attributes:
        name: Store name, e.g. ``"yolox-s"`` (referenced as ``models://yolox-s``).
        version: Model version string.
        task: What it predicts, e.g. ``"detection"`` or ``"keypoints"``.
        entry: The file the backend loads (one of ``files``).
        files: Files to fetch.
        license: License of the weights.
        license_notes: Training-data terms and other restrictions (`docs/DATA_POLICY.md`).
        source: Homepage of the model.
        preprocessing: Task-adapter metadata (input size, colour order, normalization, ...).
    """

    schema_version: ClassVar[int] = 1

    name: str
    version: str
    task: str
    entry: str
    files: tuple[ModelFile, ...]
    license: str
    license_notes: str = ""
    source: str = ""
    preprocessing: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ContractViolation(f"model name {self.name!r} must be lowercase [a-z0-9._-]")
        if not self.files:
            raise ContractViolation(f"model {self.name!r} lists no files")
        if self.entry not in {f.path for f in self.files}:
            raise ContractViolation(
                f"model {self.name!r}: entry {self.entry!r} is not one of its files"
            )
        if not self.license:
            raise ContractViolation(f"model {self.name!r} must state a license")
        object.__setattr__(self, "files", tuple(self.files))
        object.__setattr__(self, "preprocessing", MappingProxyType(dict(self.preprocessing)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelManifest:
        """Parse a manifest; unknown versions and malformed data raise ``ContractViolation``."""
        if data.get("schema_version") != cls.schema_version:
            raise ContractViolation(
                f"unsupported model manifest schema_version {data.get('schema_version')!r}"
            )
        try:
            files = tuple(ModelFile(**f) for f in data["files"])
            return cls(
                name=data["name"],
                version=str(data["version"]),
                task=data["task"],
                entry=data["entry"],
                files=files,
                license=data["license"],
                license_notes=data.get("license_notes", ""),
                source=data.get("source", ""),
                preprocessing=data.get("preprocessing", {}),
            )
        except (KeyError, TypeError) as exc:
            raise ContractViolation(f"malformed model manifest: {exc}") from None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible data."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "version": self.version,
            "task": self.task,
            "entry": self.entry,
            "files": [{k: v for k, v in vars(f).items() if v is not None} for f in self.files],
            "license": self.license,
            "license_notes": self.license_notes,
            "source": self.source,
            "preprocessing": dict(self.preprocessing),
        }
