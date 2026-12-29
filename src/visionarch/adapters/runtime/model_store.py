"""Local model store: ``models://<name>`` resolution, hash verification, and fetching (P5, DP-9).

Manifests ship with the package (``runtime/manifests/*.json``); more directories can be added with
the ``VISIONARCH_MANIFESTS`` environment variable (``os.pathsep``-separated). Files live under the
store root — ``VISIONARCH_MODELS`` or ``~/.cache/visionarch/models`` — never in git. Every load
verifies the SHA-256 of the entry file against the manifest, or against the hash recorded at first
fetch when the manifest has none yet.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from importlib import resources
from pathlib import Path

from visionarch.shared.core.artifact import ModelFile, ModelManifest
from visionarch.shared.core.errors import ConfigError, ContractViolation

SCHEME = "models://"
DERIVE = "derive://"
MODELS_ENV = "VISIONARCH_MODELS"
MANIFESTS_ENV = "VISIONARCH_MANIFESTS"
_LOCK_SUFFIX = ".sha256"
_CHUNK = 1 << 20

Progress = Callable[[str, int, int | None], None]
"""Callback ``(file, bytes_done, bytes_total_or_None)`` during downloads."""


def default_store() -> Path:
    """Store root: ``$VISIONARCH_MODELS`` or ``~/.cache/visionarch/models``."""
    configured = os.environ.get(MODELS_ENV)
    return Path(configured) if configured else Path.home() / ".cache" / "visionarch" / "models"


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_dirs() -> list[Path]:
    dirs = [Path(str(resources.files("visionarch.adapters.runtime") / "manifests"))]
    extra = os.environ.get(MANIFESTS_ENV, "")
    dirs.extend(Path(p) for p in extra.split(os.pathsep) if p)
    return dirs


def available_manifests() -> dict[str, ModelManifest]:
    """Every manifest found, by name (later directories override earlier ones)."""
    found: dict[str, ModelManifest] = {}
    for directory in _manifest_dirs():
        for file in sorted(directory.glob("*.json")) if directory.is_dir() else []:
            try:
                manifest = ModelManifest.from_dict(json.loads(file.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, ContractViolation) as exc:
                raise ConfigError(f"invalid model manifest {file}: {exc}") from None
            found[manifest.name] = manifest
    return found


def load_manifest(name: str) -> ModelManifest:
    """The manifest called ``name``."""
    manifests = available_manifests()
    if name not in manifests:
        raise ConfigError(f"unknown model {name!r}; known models: {sorted(manifests)}")
    return manifests[name]


class ModelStore:
    """Files of fetched models under ``root/<model name>/``.

    Args:
        root: Store root; defaults to :func:`default_store`.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or default_store()

    def path(self, manifest: ModelManifest, file: ModelFile) -> Path:
        """Where ``file`` of ``manifest`` lives in the store."""
        return self.root / manifest.name / file.path

    def resolve(self, manifest: ModelManifest) -> Path:
        """Path of the entry file after checking that every file exists and matches its hash."""
        for file in manifest.files:
            path = self.path(manifest, file)
            if not path.is_file():
                raise ConfigError(
                    f"model {manifest.name!r} is not in the store ({path} missing); "
                    f"fetch it with: uv run visionarch models fetch {manifest.name}"
                )
            expected = file.sha256 or self._recorded_hash(path)
            if expected is None:
                raise ConfigError(f"{path} has no pinned or recorded hash; fetch it again")
            actual = sha256_of(path)
            if actual != expected:
                raise ConfigError(
                    f"{path} is corrupted or was replaced: sha256 {actual} != expected {expected}; "
                    f"fetch it again with: uv run visionarch models fetch {manifest.name} --force"
                )
        entry = next(f for f in manifest.files if f.path == manifest.entry)
        return self.path(manifest, entry)

    def fetch(
        self, manifest: ModelManifest, *, force: bool = False, progress: Progress | None = None
    ) -> list[str]:
        """Download missing files, verify them, and return notices for unpinned hashes."""
        notices: list[str] = []
        for file in manifest.files:
            target = self.path(manifest, file)
            if target.is_file() and not force:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                download = Path(tmp) / "download"
                if file.url.startswith(DERIVE):
                    notices += self._derive(file.url, download, force=force, progress=progress)
                    staged = download
                else:
                    self._download(file.url, download, file.path, progress)
                    staged = self._extract(download, file) if file.archive_member else download
                actual = sha256_of(staged)
                if file.sha256 is not None and actual != file.sha256:
                    raise ConfigError(
                        f"downloaded {file.path} does not match its manifest: "
                        f"sha256 {actual} != {file.sha256}"
                    )
                shutil.move(str(staged), target)
            if file.sha256 is None:
                self._lock(target).write_text(actual + "\n", encoding="utf-8")
                notices.append(
                    f"{manifest.name}/{file.path}: built locally — recorded sha256 {actual}"
                    if file.url.startswith(DERIVE)
                    else f"{manifest.name}/{file.path}: no pinned sha256 — recorded {actual}; "
                    "pin it in the manifest"
                )
        return notices

    def _derive(
        self, url: str, target: Path, *, force: bool, progress: Progress | None
    ) -> list[str]:
        """Fetch the base model, then apply the named transform to its entry file."""
        transform_name, _, base_name = url.removeprefix(DERIVE).partition("/")
        if not transform_name or not base_name:
            raise ConfigError(
                f"invalid derived-model url {url!r}: use derive://<transform>/<model>"
            )
        from visionarch.adapters.runtime.onnx_transforms import (
            TRANSFORMS,  # needs the convert extra
        )

        if transform_name not in TRANSFORMS:
            raise ConfigError(
                f"unknown model transform {transform_name!r}; available: {sorted(TRANSFORMS)}"
            )
        base = load_manifest(base_name)
        notices = self.fetch(base, force=force, progress=progress)
        if progress is not None:
            progress(f"{transform_name}({base_name})", 0, None)
        TRANSFORMS[transform_name](self.resolve(base), target)
        return notices

    @staticmethod
    def _lock(path: Path) -> Path:
        return path.with_name(path.name + _LOCK_SUFFIX)

    def _recorded_hash(self, path: Path) -> str | None:
        lock = self._lock(path)
        return lock.read_text(encoding="utf-8").strip() if lock.is_file() else None

    @staticmethod
    def _download(url: str, target: Path, label: str, progress: Progress | None) -> None:
        try:
            with urllib.request.urlopen(url) as response, target.open("wb") as out:
                total = response.headers.get("Content-Length")
                size = int(total) if total else None
                done = 0
                while chunk := response.read(_CHUNK):
                    out.write(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(label, done, size)
        except OSError as exc:
            raise ConfigError(f"cannot download {url}: {exc}") from None

    @staticmethod
    def _extract(archive: Path, file: ModelFile) -> Path:
        pattern = file.archive_member or ""
        try:
            with zipfile.ZipFile(archive) as bundle:
                members = [m for m in bundle.namelist() if fnmatch.fnmatch(m, pattern)]
                if len(members) != 1:
                    raise ConfigError(
                        f"archive member {pattern!r} matched {len(members)} entries, expected 1"
                    )
                out = archive.with_name("member")
                with bundle.open(members[0]) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                return out
        except zipfile.BadZipFile:
            raise ConfigError(f"{file.url} is not a zip archive") from None


def file_uri_to_path(uri: str) -> Path:
    """Convert a ``file:`` URI to a local path on any OS, Windows drive letters included.

    Stripping the ``file://`` prefix is not enough: it leaves ``/C:/...`` on Windows (see
    ``docs/troubleshooting/2026-11-30-windows-file-uri.md``).
    """
    parsed = urllib.parse.urlparse(uri)
    if parsed.netloc not in ("", "localhost"):
        raise ConfigError(f"remote file URIs are not supported: {uri}")
    return Path(urllib.request.url2pathname(parsed.path))


def resolve_model_uri(model_uri: str, store: ModelStore | None = None) -> Path:
    """``models://<name>`` → verified path in the store; anything else is a local path or ``file://``."""
    if model_uri.startswith(SCHEME):
        return (store or ModelStore()).resolve(load_manifest(model_uri.removeprefix(SCHEME)))
    path = file_uri_to_path(model_uri) if model_uri.startswith("file:") else Path(model_uri)
    if not path.is_file():
        raise ConfigError(f"model file not found: {path}")
    return path
