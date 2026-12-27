from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from visionarch.adapters.runtime import model_store
from visionarch.adapters.runtime.model_store import (
    ModelStore,
    available_manifests,
    load_manifest,
    resolve_model_uri,
)
from visionarch.apps.cli import EXIT_CONFIG, EXIT_OK, main
from visionarch.shared.core import ConfigError, ContractViolation
from visionarch.shared.core.artifact import ModelFile, ModelManifest

pytestmark = pytest.mark.unit

PAYLOAD = b"tiny model bytes"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


def _manifest(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "name": "tiny",
        "version": "1",
        "task": "detection",
        "entry": "model.onnx",
        "files": [{"path": "model.onnx", "url": "file:///unused", "sha256": DIGEST}],
        "license": "Apache-2.0",
    }
    data.update(overrides)
    return data


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated store and manifest directory; returns the manifest directory."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    monkeypatch.setenv(model_store.MODELS_ENV, str(tmp_path / "store"))
    monkeypatch.setenv(model_store.MANIFESTS_ENV, str(manifests))
    source = tmp_path / "src.bin"
    source.write_bytes(PAYLOAD)
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("release/v1/end2end.onnx", PAYLOAD)
        bundle.writestr("release/v1/deploy.json", "{}")
    return manifests


def _write(directory: Path, data: dict[str, Any]) -> None:
    (directory / f"{data['name']}.json").write_text(json.dumps(data), encoding="utf-8")


class TestManifest:
    def test_round_trip(self) -> None:
        manifest = ModelManifest.from_dict(_manifest(preprocessing={"input_size": [32, 32]}))
        again = ModelManifest.from_dict(manifest.to_dict())
        assert again.to_dict() == manifest.to_dict()
        assert manifest.preprocessing["input_size"] == [32, 32]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"schema_version": 2},
            {"name": "Bad Name"},
            {"files": []},
            {"entry": "other.onnx"},
            {"license": ""},
            {"files": [{"path": "../escape.onnx", "url": "x"}]},
            {"files": [{"path": "model.onnx", "url": ""}]},
            {"files": [{"path": "model.onnx", "url": "x", "sha256": "abc"}]},
            {"files": [{"path": "model.onnx"}]},
        ],
    )
    def test_invalid(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ContractViolation):
            ModelManifest.from_dict(_manifest(**overrides))

    def test_builtin_manifests_are_valid(self) -> None:
        names = set(available_manifests())
        assert {"yolox-nano", "yolox-s", "rtmpose-m"} <= names
        assert ModelFile(path="a/b.onnx", url="x").sha256 is None


class TestStore:
    def test_fetch_resolve_and_tamper_detection(self, env: Path, tmp_path: Path) -> None:
        url = (tmp_path / "src.bin").as_uri()
        _write(env, _manifest(files=[{"path": "model.onnx", "url": url, "sha256": DIGEST}]))
        with pytest.raises(ConfigError, match="models fetch tiny"):
            resolve_model_uri("models://tiny")
        seen: list[int] = []
        store = ModelStore()
        assert (
            store.fetch(load_manifest("tiny"), progress=lambda _, done, __: seen.append(done)) == []
        )
        assert seen and seen[-1] == len(PAYLOAD)
        path = resolve_model_uri("models://tiny")
        assert path.read_bytes() == PAYLOAD
        store.fetch(load_manifest("tiny"))  # already present: nothing to do
        path.write_bytes(b"tampered")
        with pytest.raises(ConfigError, match="corrupted or was replaced"):
            resolve_model_uri("models://tiny")
        store.fetch(load_manifest("tiny"), force=True)
        assert resolve_model_uri("models://tiny").read_bytes() == PAYLOAD

    def test_archive_member_and_trust_on_first_use(self, env: Path, tmp_path: Path) -> None:
        url = (tmp_path / "bundle.zip").as_uri()
        files = [{"path": "end2end.onnx", "url": url, "archive_member": "*end2end.onnx"}]
        _write(env, _manifest(name="zipped", entry="end2end.onnx", files=files))
        [notice] = ModelStore().fetch(load_manifest("zipped"))
        assert DIGEST in notice and "pin it" in notice
        assert resolve_model_uri("models://zipped").read_bytes() == PAYLOAD
        lock = ModelStore().root / "zipped" / "end2end.onnx.sha256"
        lock.unlink()
        with pytest.raises(ConfigError, match="no pinned or recorded hash"):
            resolve_model_uri("models://zipped")

    @pytest.mark.parametrize(
        ("files", "message"),
        [
            ([{"path": "m.onnx", "url": "file:///does/not/exist"}], "cannot download"),
            ([{"path": "m.onnx", "url": "SRC", "sha256": "0" * 64}], "does not match"),
            ([{"path": "m.onnx", "url": "SRC", "archive_member": "*.onnx"}], "not a zip"),
            ([{"path": "m.onnx", "url": "ZIP", "archive_member": "*"}], "matched 2 entries"),
        ],
    )
    def test_fetch_failures(
        self, env: Path, tmp_path: Path, files: list[dict[str, Any]], message: str
    ) -> None:
        for f in files:
            f["url"] = {
                "SRC": (tmp_path / "src.bin").as_uri(),
                "ZIP": (tmp_path / "bundle.zip").as_uri(),
            }.get(f["url"], f["url"])
        _write(env, _manifest(name="broken", entry="m.onnx", files=files))
        with pytest.raises(ConfigError, match=message):
            ModelStore().fetch(load_manifest("broken"))

    def test_unknown_model_and_invalid_manifest(self, env: Path) -> None:
        with pytest.raises(ConfigError, match="unknown model 'nope'"):
            load_manifest("nope")
        (env / "bad.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(ConfigError, match="invalid model manifest"):
            available_manifests()

    def test_local_paths(self, tmp_path: Path) -> None:
        model = tmp_path / "m.onnx"
        model.write_bytes(PAYLOAD)
        assert resolve_model_uri(str(model)) == model
        assert resolve_model_uri(model.as_uri()) == model  # file:///C:/... on Windows
        with pytest.raises(ConfigError, match="remote file URIs"):
            resolve_model_uri("file://server/share/m.onnx")

    def test_default_store_location(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(model_store.MODELS_ENV, raising=False)
        assert model_store.default_store().parts[-3:] == (".cache", "visionarch", "models")


class TestCli:
    def _cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        return main(list(args), out=out, err=err), out.getvalue(), err.getvalue()

    def test_list_fetch_path(self, env: Path, tmp_path: Path) -> None:
        _write(
            env,
            _manifest(
                files=[
                    {"path": "model.onnx", "url": (tmp_path / "src.bin").as_uri(), "sha256": DIGEST}
                ]
            ),
        )
        code, out, _ = self._cli("models", "list")
        assert code == EXIT_OK and "tiny" in out and "missing" in out
        code, out, err = self._cli("models", "fetch", "tiny")
        assert code == EXIT_OK and "tiny:" in out and "MB" in err
        code, out, _ = self._cli("models", "path", "tiny")
        assert code == EXIT_OK and out.strip().endswith("model.onnx")
        assert "fetched" in self._cli("models", "list")[1]

    def test_errors_exit_2_and_tofu_notice(self, env: Path, tmp_path: Path) -> None:
        code, _, err = self._cli("models", "path", "nope")
        assert code == EXIT_CONFIG and "unknown model" in err
        files = [
            {
                "path": "end2end.onnx",
                "url": (tmp_path / "bundle.zip").as_uri(),
                "archive_member": "*end2end.onnx",
            }
        ]
        _write(env, _manifest(name="zipped", entry="end2end.onnx", files=files))
        code, _, err = self._cli("models", "fetch", "zipped")
        assert code == EXIT_OK and "note:" in err


class TestDerivedModels:
    def _base(self, env: Path, make_onnx: Any) -> None:
        source = Path(make_onnx("float32"))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        _write(
            env,
            _manifest(
                name="tiny",
                files=[{"path": "model.onnx", "url": source.as_uri(), "sha256": digest}],
            ),
        )

    def test_fp16_is_built_from_the_base_model(self, env: Path, make_onnx: Any) -> None:
        import onnx

        self._base(env, make_onnx)
        files = [{"path": "model.fp16.onnx", "url": "derive://fp16/tiny"}]
        _write(env, _manifest(name="tiny-fp16", entry="model.fp16.onnx", files=files))
        steps: list[str] = []
        notices = ModelStore().fetch(
            load_manifest("tiny-fp16"), progress=lambda label, *_: steps.append(label)
        )
        assert "fp16(tiny)" in steps
        assert len(notices) == 1 and "built locally" in notices[0]
        path = resolve_model_uri("models://tiny-fp16")  # verified against the recorded hash
        model = onnx.load(str(path))
        assert model.graph.input[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
        assert resolve_model_uri("models://tiny").is_file()  # the base was fetched on the way

    @pytest.mark.parametrize(
        ("url", "message"),
        [("derive://fp16", "invalid derived-model url"), ("derive://int3/tiny", "unknown model")],
    )
    def test_invalid_derivations(self, env: Path, make_onnx: Any, url: str, message: str) -> None:
        self._base(env, make_onnx)
        _write(env, _manifest(name="bad", files=[{"path": "model.onnx", "url": url}]))
        with pytest.raises(ConfigError, match=message):
            ModelStore().fetch(load_manifest("bad"))

    def test_builtin_fp16_manifests_derive_from_their_base(self) -> None:
        manifests = available_manifests()
        for name in ("yolox-nano", "yolox-s", "rtmpose-m"):
            derived = manifests[f"{name}-fp16"]
            assert derived.files[0].url == f"derive://fp16/{name}"
            assert derived.preprocessing == manifests[name].preprocessing
