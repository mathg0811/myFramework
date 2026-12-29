from __future__ import annotations

import io
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from visionarch.shared.core.errors import ConfigError, ContractViolation
from visionarch_data.cli import EXIT_CONFIG, EXIT_OK, EXIT_PROBLEMS, main
from visionarch_data.contracts import ClipEntry, ClipManifest, MediaInfo
from visionarch_data.ingest import Provenance, ingest, verify
from visionarch_data.manifest_io import load_manifest, save_manifest
from visionarch_data.media import probe_media


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("VISIONARCH_DATA", str(root))
    return root


@pytest.fixture
def make_clip(data_root: Path) -> Callable[..., Path]:
    """``make_clip(relative_path, frames=5, seed=0)``: a small MJPG video under the data root."""

    def make(relative: str, frames: int = 5, seed: int = 0) -> Path:
        path = data_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 25.0, (64, 48))
        rng = np.random.default_rng(seed)
        for _ in range(frames):
            writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
        writer.release()
        return path

    return make


SHA = "a" * 64
MEDIA = MediaInfo(width=64, height=48, fps=25.0, frames=5)


def _entry(**overrides: Any) -> ClipEntry:
    fields: dict[str, Any] = {
        "id": "volley-a-0001",
        "tier": "A",
        "source": "self-recorded",
        "license": "CC-BY-4.0",
        "sha256": SHA,
        "path": "volleyball_pose/A/clip.avi",
        "media": MEDIA,
        "consent": "yes",
        "added": "2026-12-01",
    }
    fields.update(overrides)
    return ClipEntry(**fields)


PROVENANCE = Provenance(
    tier="A", source="self-recorded", license="CC-BY-4.0", consent="yes", id_prefix="volley-a"
)


class TestContracts:
    def test_round_trip(self) -> None:
        manifest = ClipManifest(project="volleyball_pose", clips=(_entry(),))
        assert ClipManifest.from_dict(manifest.to_dict()) == manifest
        assert manifest.by_id("volley-a-0001").media.duration_s == pytest.approx(0.2)
        with pytest.raises(ContractViolation, match="no clip"):
            manifest.by_id("nope")

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"id": "Bad Id"}, "id must be"),
            ({"tier": "C"}, "tier"),
            ({"consent": "maybe"}, "consent"),
            ({"consent": "no"}, "needs recorded consent"),
            ({"source": ""}, "source and license"),
            ({"sha256": "abc"}, "sha256"),
            ({"path": "/abs/clip.avi"}, "relative"),
            ({"path": "../clip.avi"}, "relative"),
            ({"path": "a\\b.avi"}, "relative"),
            ({"added": "yesterday"}, "ISO date"),
        ],
    )
    def test_invalid_entries(self, overrides: dict[str, Any], message: str) -> None:
        with pytest.raises(ContractViolation, match=message):
            _entry(**overrides)

    def test_tier_b_without_consent_is_allowed(self) -> None:
        assert _entry(tier="B", consent="no").tier == "B"

    def test_manifest_invariants(self) -> None:
        with pytest.raises(ContractViolation, match="duplicate id"):
            ClipManifest(project="p", clips=(_entry(), _entry(sha256="b" * 64, path="x.avi")))
        with pytest.raises(ContractViolation, match="duplicate sha256"):
            ClipManifest(project="p", clips=(_entry(), _entry(id="volley-a-0002", path="x.avi")))
        with pytest.raises(ContractViolation, match="project name"):
            ClipManifest(project="Bad Name")
        with pytest.raises(ContractViolation, match="schema"):
            ClipManifest.from_dict({"schema_version": 2, "project": "p"})
        with pytest.raises(ContractViolation, match="invalid clip manifest"):
            ClipManifest.from_dict({"schema_version": 1, "project": "p", "clips": [{"id": "x"}]})
        with pytest.raises(ContractViolation, match="invalid media"):
            MediaInfo(width=0, height=1, fps=1.0, frames=1)


class TestManifestFiles:
    def test_save_and_load(self, tmp_path: Path) -> None:
        path = tmp_path / "manifests" / "clips.yaml"
        assert load_manifest(path, project="volleyball_pose").clips == ()
        manifest = ClipManifest(project="volleyball_pose", clips=(_entry(),))
        save_manifest(path, manifest)
        assert load_manifest(path) == manifest
        assert path.read_text(encoding="utf-8").startswith("schema_version: 1\nproject:")
        with pytest.raises(ConfigError, match="belongs to project"):
            load_manifest(path, project="other")

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[1, 2]", "expected a mapping"),
            ("{unclosed", "cannot read"),
            ("schema_version: 9", "schema"),
        ],
    )
    def test_invalid_files(self, tmp_path: Path, text: str, message: str) -> None:
        path = tmp_path / "m.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_manifest(path)


class TestIngest:
    def test_ingest_is_idempotent_and_numbers_ids(
        self, data_root: Path, make_clip: Callable[..., Path]
    ) -> None:
        a = make_clip("volleyball_pose/A/self/a.avi", seed=1)
        b = make_clip("volleyball_pose/A/self/b.avi", seed=2)
        empty = ClipManifest(project="volleyball_pose")
        first = ingest([a], empty, PROVENANCE, data_root=data_root, today=lambda: date(2026, 12, 1))
        [entry] = first.added
        assert entry.id == "volley-a-0001" and entry.path == "volleyball_pose/A/self/a.avi"
        assert entry.media == MediaInfo(width=64, height=48, fps=25.0, frames=5)
        assert entry.added == "2026-12-01"
        second = ingest([a, b], first.manifest, PROVENANCE, data_root=data_root)
        assert [e.id for e in second.added] == ["volley-a-0002"]
        assert second.unchanged == (entry,)
        assert verify(second.manifest, data_root=data_root) == []

    def test_changed_and_missing_files(
        self, data_root: Path, make_clip: Callable[..., Path]
    ) -> None:
        a = make_clip("p/a.avi", seed=1)
        manifest = ingest([a], ClipManifest(project="p"), PROVENANCE, data_root=data_root).manifest
        make_clip("p/a.avi", seed=9)  # same path, new content
        assert "content changed" in verify(manifest, data_root=data_root)[0]
        with pytest.raises(ConfigError, match="different content"):
            ingest([a], manifest, PROVENANCE, data_root=data_root)
        a.unlink()
        assert "missing" in verify(manifest, data_root=data_root)[0]

    def test_rejections(
        self, data_root: Path, tmp_path: Path, make_clip: Callable[..., Path]
    ) -> None:
        outside = tmp_path / "outside.avi"
        outside.write_bytes(b"x")
        empty = ClipManifest(project="p")
        with pytest.raises(ConfigError, match="outside the data root"):
            ingest([outside], empty, PROVENANCE, data_root=data_root)
        with pytest.raises(ConfigError, match="not a file"):
            ingest([data_root / "nothing.avi"], empty, PROVENANCE, data_root=data_root)
        bad_prefix = Provenance(
            tier="A", source="s", license="l", consent="yes", id_prefix="Bad Prefix"
        )
        with pytest.raises(ConfigError, match="invalid id prefix"):
            ingest([make_clip("p/a.avi")], empty, bad_prefix, data_root=data_root)
        broken = data_root / "broken.avi"
        broken.write_bytes(b"not a video")
        with pytest.raises(ConfigError, match=r"cannot decode|no usable"):
            probe_media(broken)


class TestCli:
    def _cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        return main(list(args), out=out, err=err), out.getvalue(), err.getvalue()

    def test_ingest_and_verify(
        self, data_root: Path, tmp_path: Path, make_clip: Callable[..., Path]
    ) -> None:
        clip = make_clip("volleyball_pose/A/self/a.avi")
        manifest = tmp_path / "clips.yaml"
        ingest_args = [
            "ingest", "--manifest", str(manifest), "--project", "volleyball_pose", "--tier", "A",
            "--source", "self-recorded", "--license", "CC-BY-4.0", "--consent", "yes",
            "--prefix", "volley-a", str(clip),
        ]  # fmt: skip
        code, out, _ = self._cli(*ingest_args)
        assert code == EXIT_OK and "added      volley-a-0001" in out
        code, out, _ = self._cli(*ingest_args)
        assert code == EXIT_OK and "registered volley-a-0001" in out
        assert self._cli("verify", "--manifest", str(manifest))[0] == EXIT_OK
        clip.unlink()
        code, out, _ = self._cli("verify", "--manifest", str(manifest))
        assert code == EXIT_PROBLEMS and "1 problem(s)" in out

    def test_errors(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("VISIONARCH_DATA", raising=False)
        code, _, err = self._cli("verify", "--manifest", str(tmp_path / "m.yaml"))
        assert code == EXIT_CONFIG and "VISIONARCH_DATA" in err
