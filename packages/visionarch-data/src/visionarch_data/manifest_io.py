"""Clip manifests as YAML files (``projects/<name>/data/manifests/*.yaml``); the YAML adapter."""

from __future__ import annotations

from pathlib import Path

import yaml

from visionarch.core.errors import ConfigError, ContractViolation
from visionarch_data.contracts import ClipManifest


def load_manifest(path: str | Path, *, project: str | None = None) -> ClipManifest:
    """Read a manifest; a missing file gives an empty manifest when ``project`` is given.

    Raises:
        ConfigError: If the file cannot be read or is not a valid manifest.
    """
    file = Path(path)
    if not file.exists() and project is not None:
        return ClipManifest(project=project)
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read manifest {file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{file}: a manifest is a mapping")
    try:
        manifest = ClipManifest.from_dict(data)
    except ContractViolation as exc:
        raise ConfigError(f"{file}: {exc}") from exc
    if project is not None and manifest.project != project:
        raise ConfigError(f"{file} belongs to project {manifest.project!r}, not {project!r}")
    return manifest


def save_manifest(path: str | Path, manifest: ClipManifest) -> None:
    """Write a manifest (stable key order, LF line endings), replacing the file atomically."""
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(manifest.to_dict(), sort_keys=False, allow_unicode=True, width=100)
    staged = file.with_name(file.name + ".tmp")
    with staged.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    staged.replace(file)
