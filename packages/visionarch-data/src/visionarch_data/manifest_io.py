"""Data-engine files: clip manifests and dataset versions (YAML, committed), annotation sets (JSON).

The YAML adapter of the package (DP-6). Manifests live in ``projects/<name>/data/manifests/``,
dataset versions in ``projects/<name>/data/datasets/``, annotation sets under ``$VISIONARCH_DATA``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.calibrate import VenueReference
from visionarch_data.contracts import (
    AnnotationSet,
    ClipManifest,
    DatasetVersion,
    FrameSignals,
    ReviewQueue,
)


def load_manifest(path: str | Path, *, project: str | None = None) -> ClipManifest:
    """Read a manifest; a missing file gives an empty manifest when ``project`` is given.

    Raises:
        ConfigError: If the file cannot be read or is not a valid manifest.
    """
    file = Path(path)
    if not file.exists() and project is not None:
        return ClipManifest(project=project)
    data = _read_yaml(file)
    try:
        manifest = ClipManifest.from_dict(data)
    except ContractViolation as exc:
        raise ConfigError(f"{file}: {exc}") from exc
    if project is not None and manifest.project != project:
        raise ConfigError(f"{file} belongs to project {manifest.project!r}, not {project!r}")
    return manifest


def save_manifest(path: str | Path, manifest: ClipManifest) -> None:
    """Write a manifest (stable key order, LF line endings), replacing the file atomically."""
    text = yaml.safe_dump(manifest.to_dict(), sort_keys=False, allow_unicode=True, width=100)
    _write_text(Path(path), text)


def load_dataset(path: str | Path) -> DatasetVersion:
    """Read a dataset version.

    Raises:
        ConfigError: If the file cannot be read or is not a valid dataset version.
    """
    data = _read_yaml(Path(path))
    try:
        return DatasetVersion.from_dict(data)
    except ContractViolation as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def save_dataset(path: str | Path, dataset: DatasetVersion) -> None:
    """Write a dataset version (YAML, stable key order)."""
    _write_text(Path(path), yaml.safe_dump(dataset.to_dict(), sort_keys=False, width=100))


def load_annotations(path: str | Path) -> AnnotationSet:
    """Read an annotation set (JSON).

    Raises:
        ConfigError: If the file cannot be read or is not a valid annotation set.
    """
    file = Path(path)
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return AnnotationSet.from_dict(data)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read annotations {file}: {exc}") from exc
    except ContractViolation as exc:
        raise ConfigError(f"{file}: {exc}") from exc


def save_annotations(path: str | Path, annotations: AnnotationSet) -> None:
    """Write an annotation set (compact JSON, one file)."""
    _write_text(Path(path), json.dumps(annotations.to_dict(), separators=(",", ":")) + "\n")


def save_signals(path: str | Path, signals: tuple[FrameSignals, ...]) -> None:
    """Write teacher frame signals (JSON)."""
    data = {"schema_version": 1, "signals": [s.to_dict() for s in signals]}
    _write_text(Path(path), json.dumps(data, separators=(",", ":")) + "\n")


def load_signals(path: str | Path) -> tuple[FrameSignals, ...]:
    """Read teacher frame signals.

    Raises:
        ConfigError: If the file cannot be read or is invalid.
    """
    data = _read_json(Path(path))
    if data.get("schema_version") != 1:
        raise ConfigError(f"{path}: frame signals schema {data.get('schema_version')!r}")
    try:
        return tuple(FrameSignals.from_dict(s) for s in data["signals"])
    except (KeyError, TypeError, ValueError, ContractViolation) as exc:
        raise ConfigError(f"{path}: invalid frame signals ({exc!r})") from None


def save_queue(path: str | Path, queue: ReviewQueue) -> None:
    """Write a review queue (JSON, readable)."""
    _write_text(Path(path), json.dumps(queue.to_dict(), indent=1) + "\n")


def load_queue(path: str | Path) -> ReviewQueue:
    """Read a review queue.

    Raises:
        ConfigError: If the file cannot be read or is invalid.
    """
    try:
        return ReviewQueue.from_dict(_read_json(Path(path)))
    except ContractViolation as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_venue_point_names(path: str | Path) -> tuple[str, tuple[str, ...]]:
    """Venue profile name and its reference names, in file order (for the labelling tool).

    Raises:
        ConfigError: Unreadable file, no references, or a duplicate name.
    """
    file = Path(path)
    data = _read_yaml(file)
    references = data.get("references")
    if not isinstance(references, list) or not references:
        raise ConfigError(f"{file}: a venue profile needs a non-empty 'references' list")
    names = tuple(str(r.get("name", "")) for r in references if isinstance(r, dict))
    if len(names) != len(references) or not all(names) or len(set(names)) != len(names):
        raise ConfigError(f"{file}: every reference needs a unique name")
    return str(data.get("name", file.stem)), names


def load_venue(path: str | Path) -> tuple[str, tuple[VenueReference, ...]]:
    """Venue profile name and its references with world positions and tolerances.

    Raises:
        ConfigError: Unreadable file, or a reference without a name, a 3D position, or a
            non-negative tolerance.
    """
    file = Path(path)
    name, names = load_venue_point_names(file)
    references = []
    for raw in _read_yaml(file)["references"]:
        try:
            world = tuple(float(v) for v in raw["world"])
            tolerance = float(raw.get("tolerance_m", 0.02))
        except (KeyError, TypeError, ValueError):
            raise ConfigError(
                f"{file}: reference {raw.get('name')!r} needs world: [x, y, z]"
            ) from None
        if len(world) != 3 or tolerance < 0:
            raise ConfigError(f"{file}: reference {raw['name']!r}: 3D world, tolerance >= 0")
        references.append(
            VenueReference(
                name=str(raw["name"]), world=(world[0], world[1], world[2]), tolerance_m=tolerance
            )
        )
    assert tuple(r.name for r in references) == names
    return name, tuple(references)


def _read_json(file: Path) -> dict[str, Any]:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read {file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{file}: expected a JSON object")
    return data


def _read_yaml(file: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {file}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{file}: expected a mapping")
    return data


def _write_text(file: Path, text: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    staged = file.with_name(file.name + ".tmp")
    with staged.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    staged.replace(file)
