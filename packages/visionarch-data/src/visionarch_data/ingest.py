"""Register media files in a project's clip manifest and verify them later (ADR-0001 ``ingest``)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from visionarch.adapters.runtime.model_store import sha256_of
from visionarch.shared.core.errors import ConfigError
from visionarch_data.contracts import ClipEntry, ClipManifest, Consent, MediaInfo, Tier
from visionarch_data.media import probe_media


@dataclass(frozen=True, kw_only=True)
class Provenance:
    """What every file of one ingest call shares.

    Attributes:
        tier: Data tier (DATA_POLICY §1).
        source: Origin (URL, dataset name, ``self-recorded``).
        license: SPDX identifier or license name.
        consent: Consent state for footage of people.
        id_prefix: New ids are ``<prefix>-0001``, ``<prefix>-0002``, ...
        license_notes: Extra terms.
    """

    tier: Tier
    source: str
    license: str
    consent: Consent
    id_prefix: str
    license_notes: str = ""


@dataclass(frozen=True)
class IngestResult:
    """The updated manifest and what happened to each file."""

    manifest: ClipManifest
    added: tuple[ClipEntry, ...]
    unchanged: tuple[ClipEntry, ...]


def ingest(
    files: Sequence[Path],
    manifest: ClipManifest,
    provenance: Provenance,
    *,
    data_root: Path,
    probe: Callable[[Path], MediaInfo] = probe_media,
    today: Callable[[], date] = date.today,
) -> IngestResult:
    """Hash, probe, and register ``files``; files already registered are left as they are.

    Raises:
        ConfigError: If a file is outside the data root, unreadable, or registered under the same
            path with different content (re-ingesting must not silently replace data).
    """
    root = data_root.resolve()
    by_sha = {c.sha256: c for c in manifest.clips}
    by_path = {c.path: c for c in manifest.clips}
    added: list[ClipEntry] = []
    unchanged: list[ClipEntry] = []
    next_number = _next_number(manifest, provenance.id_prefix)
    for file in files:
        relative = _relative(file, root)
        if not file.is_file():
            raise ConfigError(f"not a file: {file}")
        digest = sha256_of(file)
        if digest in by_sha:
            unchanged.append(by_sha[digest])
            continue
        if relative in by_path:
            raise ConfigError(
                f"{relative} is registered as {by_path[relative].id} with different content; "
                "restore the original or register the new file under another name"
            )
        entry = ClipEntry(
            id=f"{provenance.id_prefix}-{next_number:04d}",
            tier=provenance.tier,
            source=provenance.source,
            license=provenance.license,
            license_notes=provenance.license_notes,
            sha256=digest,
            path=relative,
            media=probe(file),
            consent=provenance.consent,
            added=today().isoformat(),
        )
        next_number += 1
        added.append(entry)
        by_sha[digest] = by_path[relative] = entry
    updated = replace(manifest, clips=(*manifest.clips, *added))
    return IngestResult(updated, tuple(added), tuple(unchanged))


def verify(manifest: ClipManifest, *, data_root: Path) -> list[str]:
    """Problems with the stored files: missing, or changed since they were registered."""
    problems = []
    for clip in manifest.clips:
        file = data_root.joinpath(*clip.path.split("/"))
        if not file.is_file():
            problems.append(f"{clip.id}: missing ({clip.path})")
        elif sha256_of(file) != clip.sha256:
            problems.append(f"{clip.id}: content changed since it was registered ({clip.path})")
    return problems


def _relative(file: Path, root: Path) -> str:
    try:
        return file.resolve().relative_to(root).as_posix()
    except ValueError:
        raise ConfigError(
            f"{file} is outside the data root {root}; move it under VISIONARCH_DATA first"
        ) from None


def _next_number(manifest: ClipManifest, prefix: str) -> int:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", prefix):
        raise ConfigError(f"invalid id prefix {prefix!r}")
    pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
    numbers = [int(m.group(1)) for c in manifest.clips if (m := pattern.match(c.id))]
    return max(numbers, default=0) + 1
