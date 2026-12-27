from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from visionarch.adapters.io.sinks.jsonl import JsonLinesSink
from visionarch.adapters.io.sources.synthetic import SyntheticSource
from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.apps.build import build_runner, run_config
from visionarch.apps.config import assemble
from visionarch.apps.config.assemble import build_components, import_plugins
from visionarch.apps.config.loader import load_config, parse_config
from visionarch.apps.testing import ScriptedModel
from visionarch.modules.guardrails.rules.basic import ConfidenceFloor
from visionarch.modules.tasks.fake_detector import FakeDetector
from visionarch.shared.core import (
    TASK_MODELS,
    BackendUnavailable,
    ConfigError,
    InferenceBackend,
)

pytestmark = pytest.mark.unit


def _config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "source": {"type": "synthetic", "num_frames": 6, "width": 64, "height": 48, "square": 8},
        "model": {
            "type": "fake_detector",
            "input_size": [32, 32],
            "backend": {"type": "fake", "model_uri": "fake://detector"},
        },
        "guardrails": [{"type": "confidence_floor", "threshold": 0.5}],
        "sinks": [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}],
    }
    data.update(overrides)
    return data


class TestLoader:
    def test_yaml_file(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text(
            "source: {type: synthetic}\nmodel: {type: m}\nsinks: [{type: jsonl, path: x}]\n",
            encoding="utf-8",
        )
        config = load_config(path)
        assert config.version == 1
        assert config.source.kwargs == {}
        assert config.sinks[0].kwargs == {"path": "x"}
        assert config.fallback.type == "default"
        assert config.runner.policy == "block"

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("source: [unclosed", "not valid YAML"),
            ("- just\n- a list\n", "mapping at the top level"),
            ("version: 2\nsource: {type: s}\nmodel: {type: m}\nsinks: [{type: j}]\n", "version"),
            ("source: {type: s}\nmodel: {type: m}\nsinks: []\n", "sinks"),
            ("source: {type: s}\nmodel: {type: m}\nsinks: [{type: j}]\nextra: 1\n", "extra"),
            (
                "source: {type: s}\nmodel: {type: m}\nsinks: [{type: j}]\n"
                "runner: {queue_size: 0}\n",
                "runner.queue_size",
            ),
        ],
    )
    def test_invalid_files(self, tmp_path: Path, text: str, message: str) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_config(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read"):
            load_config(tmp_path / "missing.yaml")


class TestAssembly:
    def test_builds_every_component(self, tmp_path: Path) -> None:
        components = build_components(parse_config(_config(tmp_path)))
        assert isinstance(components.source, SyntheticSource)
        assert isinstance(components.model, FakeDetector)
        assert isinstance(components.guardrails[0], ConfidenceFloor)
        assert isinstance(components.sinks[0], JsonLinesSink)
        assert components.fallback_model is None
        for sink in components.sinks:
            sink.close()

    def test_options_are_validated_and_coerced(self, tmp_path: Path) -> None:
        model = build_components(parse_config(_config(tmp_path))).model
        assert model.model_id == "fake_detector-32x32"  # list [32, 32] → tuple

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            ({"source": {"type": "nope"}}, "unknown source 'nope'; registered: .*synthetic"),
            ({"source": {"type": "synthetic", "frames": 3}}, r"unknown option\(s\) \['frames'\]"),
            ({"source": {"type": "synthetic", "num_frames": "many"}}, "num_frames"),
            ({"source": {"type": "jsonl"}}, "unknown source"),
            ({"sinks": [{"type": "jsonl"}]}, r"missing required option\(s\) \['path'\]"),
            (
                {"sinks": [{"type": "jsonl", "path": "x", "metrics": 1}]},
                "provided by the framework",
            ),
            ({"guardrails": [{"type": "confidence_floor", "threshold": 2}]}, "threshold"),
            ({"fallback": {"type": "default", "on_exhausted": "explode"}}, "on_exhausted"),
        ],
    )
    def test_assembly_errors(self, tmp_path: Path, override: dict[str, Any], message: str) -> None:
        with pytest.raises(ConfigError, match=message):
            build_components(parse_config(_config(tmp_path, **override)))

    def test_backend_errors(self, tmp_path: Path) -> None:
        model = {"type": "fake_detector", "backend": {"type": "fake", "model_uri": "fake://x"}}
        with pytest.raises(ConfigError, match="unknown fake model"):
            build_components(parse_config(_config(tmp_path, model=model)))
        model["backend"] = {"type": "fake", "model_uri": "fake://detector", "device": "cuda"}
        with pytest.raises(BackendUnavailable, match="CPU only"):
            build_components(parse_config(_config(tmp_path, model=model)))

    def test_model_that_takes_no_backend(self, tmp_path: Path) -> None:
        TASK_MODELS.add("test-scripted", ScriptedModel)
        try:
            no_backend = {"type": "test-scripted"}
            assert isinstance(
                build_components(parse_config(_config(tmp_path, model=no_backend))).model,
                ScriptedModel,
            )
            with_backend = {
                **no_backend,
                "backend": {"type": "fake", "model_uri": "fake://detector"},
            }
            with pytest.raises(ConfigError, match="does not take a backend"):
                build_components(parse_config(_config(tmp_path, model=with_backend)))
        finally:
            TASK_MODELS._items.pop("test-scripted")

    def test_backend_must_match_the_task_contract(self) -> None:
        from visionarch.adapters.runtime.fake import FakeBackend
        from visionarch.shared.core import TensorSpec

        backend: InferenceBackend = FakeBackend(
            (TensorSpec("x", (1,), "float32"),), (TensorSpec("y", (1,), "float32"),)
        )
        with pytest.raises(ConfigError, match="needs input 'images'"):
            FakeDetector(backend)

    def test_plugins(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot import plugin"):
            build_components(parse_config(_config(tmp_path, plugins=["no.such.module"])))

    def test_unavailable_builtin_is_explained(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setitem(
            assemble._unavailable, "visionarch.adapters.io.sources.fancy", "No module named 'x'"
        )
        with pytest.raises(
            ConfigError, match=r"failed to import: visionarch\.adapters\.io\.sources\.fancy"
        ):
            build_components(parse_config(_config(tmp_path, source={"type": "fancy"})))
        import_plugins(["no.such.module"], optional=True)
        assert "no.such.module" in assemble._unavailable
        assemble._unavailable.pop("no.such.module")


class TestBuildAndRun:
    def test_run_config_end_to_end(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        import yaml

        path.write_text(yaml.safe_dump(_config(tmp_path, runner={"max_observations": 4})), "utf-8")
        metrics = InMemoryMetrics()
        summary = run_config(path, metrics=metrics)
        assert summary.records == 4
        lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        assert [r["obs_id"] for r in records] == [0, 1, 2, 3]
        assert records[0]["model_id"] == "fake_detector-32x32"
        assert metrics.values("backend.infer.latency_s")  # metrics reached the injected backend

    def test_sinks_are_closed_when_assembly_fails(self, tmp_path: Path) -> None:
        bad = _config(tmp_path, model={**_config(tmp_path)["model"], "stream": "cam9"})
        with pytest.raises(ConfigError, match="required stream 'cam9'"):
            build_runner(parse_config(bad))
        assert (tmp_path / "out.jsonl").exists()

    def test_fault_options_reach_the_fake_backend(self, tmp_path: Path) -> None:
        model = _config(tmp_path)["model"]
        model["backend"]["options"] = {"faults": {"nan_on_calls": [2]}}
        summary = build_runner(parse_config(_config(tmp_path, model=model))).run()
        assert summary.fallbacks == {"emit_empty": 1}


class TestNestedComponents:
    def _pose(self, tmp_path: Path, **model: Any) -> dict[str, Any]:
        section: dict[str, Any] = {
            "type": "top_down_pose",
            "backend": {"type": "fake", "model_uri": "fake://pose"},
            "detector": {
                "type": "fake_detector",
                "num_classes": 1,
                "backend": {"type": "fake", "model_uri": "fake://detector"},
            },
            "person_guards": [{"type": "person_cap", "max_persons": 3}],
        }
        section.update(model)
        return _config(tmp_path, model=section)

    def test_nested_detector_and_guards_are_built(self, tmp_path: Path) -> None:
        from visionarch.modules.tasks.pose.top_down import TopDownPose

        model = build_components(parse_config(self._pose(tmp_path))).model
        assert isinstance(model, TopDownPose)
        assert model.model_id.startswith("top_down[fake_detector-320x320+")

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            (
                {"detector": {"type": "fake_detector", "backend": {"model_uri": "x"}}},
                r"\(top_down_pose\)\.detector: invalid",
            ),
            ({"person_guards": [{"threshold": 1}]}, r"person_guards\[0\]"),
            ({"person_guards": [{"type": "person_cap", "max_persons": 0}]}, "max_persons"),
            ({"detector": {"type": "nope"}}, "unknown task model 'nope'"),
        ],
    )
    def test_nested_errors_name_the_path(
        self, tmp_path: Path, override: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ConfigError, match=message):
            build_components(parse_config(self._pose(tmp_path, **override)))

    def test_fake_detector_num_classes(self, tmp_path: Path) -> None:
        model = {
            "type": "fake_detector",
            "num_classes": 0,
            "backend": {"type": "fake", "model_uri": "fake://detector"},
        }
        with pytest.raises(ConfigError, match="num_classes"):
            build_components(parse_config(_config(tmp_path, model=model)))


def test_with_source_swaps_only_the_source(tmp_path: Path) -> None:
    from visionarch.apps.config.loader import with_source

    config = parse_config(_config(tmp_path))
    swapped = with_source(config, {"type": "synthetic", "num_frames": 2})
    assert swapped.source.kwargs == {"num_frames": 2}
    assert swapped.model == config.model and swapped.sinks == config.sinks
    with pytest.raises(ConfigError, match="source replaced"):
        with_source(config, {"num_frames": 2})


def test_analyzers_are_assembled_and_their_outputs_reach_the_sinks(tmp_path: Path) -> None:
    tracker = {"type": "iou_tracker", "input": "detections", "input_kind": "detections"}
    config = parse_config(_config(tmp_path, analyzers=[tracker]))
    runner = build_runner(config)
    runner.run()
    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert first["predictions"]["tracks"]["kind"] == "tracks"


def test_an_analyzer_reading_a_missing_output_fails_at_assembly(tmp_path: Path) -> None:
    config = parse_config(_config(tmp_path, analyzers=[{"type": "iou_tracker"}]))
    with pytest.raises(ConfigError, match="nothing before it produces"):
        build_runner(config)
