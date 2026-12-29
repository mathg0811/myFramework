from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from visionarch.apps.bench import (
    REPORT_KIND,
    BenchOptions,
    load_report,
    render_markdown,
    run_benchmark,
    write_report,
)
from visionarch.apps.bench import environment as env_mod
from visionarch.apps.bench.system import GpuMonitor, peak_rss_bytes
from visionarch.apps.cli import EXIT_CONFIG, EXIT_ERROR, EXIT_OK, main
from visionarch.shared.core import ConfigError

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
GPU_LINES = "1000, 10.5, 40, 1500\n[N/A], 1, 2, 3\nbad\n1200, 12.5, 60, 1700\n"
FAKE_SMI = [sys.executable, "-c", f"import sys; sys.stdout.write({GPU_LINES!r})"]


def _config(tmp_path: Path, frames: int = 20, **extra: Any) -> Path:
    data: dict[str, Any] = yaml.safe_load(
        (REPO / "configs" / "demo_synthetic.yaml").read_text("utf-8")
    )
    data["source"]["num_frames"] = frames
    data["model"]["backend"].pop("options", None)
    data["sinks"] = [{"type": "jsonl", "path": str(tmp_path / "out.jsonl")}]
    data.update(extra)
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _environment() -> dict[str, Any]:
    return {
        "os": "TestOS",
        "python": "3.11",
        "machine": "x86_64",
        "cpu": "Test CPU",
        "cpu_count": 4,
        "packages": {"numpy": "2"},
        "onnxruntime": {"version": "1", "providers": ["CPUExecutionProvider"]},
        "gpus": [
            {
                "name": "Test GPU",
                "driver_version": "580",
                "memory.total": "6141 MiB",
                "power.limit": "44 W",
                "pstate": "P0",
                "clocks.sm": "1500 MHz",
                "clocks.max.sm": "2500 MHz",
                "clocks.mem": "8000 MHz",
                "temperature.gpu": "50",
            }
        ],
        "power_source": "ac",
        "git": {"commit": "0123456789abcdef", "dirty": False},
    }


def _report(tmp_path: Path, **options: Any) -> dict[str, Any]:
    return run_benchmark(
        _config(tmp_path),
        BenchOptions(**{"warmup": 3, "repeat": 2, **options}),
        monitor=lambda: GpuMonitor(command=FAKE_SMI),
        environment=_environment,
    )


class TestHarness:
    def test_report_structure_and_warmup_exclusion(self, tmp_path: Path) -> None:
        report = _report(tmp_path)
        assert report["kind"] == REPORT_KIND and report["schema_version"] == 1
        assert report["label"] == "bench"
        assert report["model_ids"] == ["fake_detector-320x320"]
        assert len(report["repetitions"]) == 2
        assert all(rep["records"] == 20 for rep in report["repetitions"])
        latency = report["latency_s"]
        # 2 repetitions x (20 records - 3 warm-up) samples per per-observation metric
        assert latency["stage.predict.latency_s"]["n"] == 34
        assert latency["pipeline.latency_s"]["n"] == 34
        assert "backend.infer.latency_s{backend=fake}" in latency
        stats = latency["pipeline.latency_s"]
        assert stats["p50"] <= stats["p95"] <= stats["p99"] <= stats["max"]
        assert report["throughput_fps"]["min"] > 0
        gpu = report["memory"]["gpu"]
        assert gpu["samples"] == 4 and gpu["memory_used_peak_mib"] == 1200
        assert gpu["power_mean_w"] == pytest.approx(11.5)
        assert report["options"]["warmup"] == 3
        json.dumps(report)  # serializable as is

    def test_observation_limit_and_no_gpu_monitor(self, tmp_path: Path) -> None:
        report = _report(tmp_path, observations=8, repeat=1, gpu_monitor=False, label="cpu")
        assert report["repetitions"][0]["records"] == 8
        assert report["memory"]["gpu"] is None and report["label"] == "cpu"

    def test_too_few_records(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="need more than warmup"):
            run_benchmark(_config(tmp_path, frames=3), BenchOptions(warmup=3), environment=dict)

    @pytest.mark.parametrize(
        "options",
        [{"warmup": -1}, {"repeat": 0}, {"warmup": 5, "observations": 6}],
    )
    def test_invalid_options(self, options: dict[str, Any]) -> None:
        with pytest.raises(ConfigError):
            BenchOptions(**options)


def test_realtime_video_mode(tmp_path: Path, make_video: Any) -> None:
    source = {"type": "video_file", "path": make_video(num_frames=16, fps=400.0), "realtime": True}
    report = run_benchmark(
        _config(tmp_path, source=source),
        BenchOptions(warmup=2, repeat=1, gpu_monitor=False),
        environment=_environment,
    )
    assert report["config"]["realtime"] is True and report["config"]["source"] == "video_file"
    counts = report["repetitions"][0]["counts"]
    skipped = sum(v for k, v in counts.items() if k.startswith("source.skipped"))
    assert report["repetitions"][0]["records"] + skipped == 16
    assert "real-time playback" in render_markdown([report])
    text = render_markdown([report, report])
    assert "| mode | real time, queue 8 block |" in text and "frames skipped (late)" in text


class TestProbes:
    def test_gpu_monitor_without_nvidia_smi(self) -> None:
        monitor = GpuMonitor(command=[])
        assert not monitor.available
        with monitor:
            pass
        assert monitor.summary() is None

    def test_gpu_monitor_command_that_cannot_start(self, tmp_path: Path) -> None:
        with GpuMonitor(command=[str(tmp_path / "no-such-tool")]) as monitor:
            pass
        assert monitor.available and monitor.summary() is None

    def test_default_command_uses_nvidia_smi_when_present(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
        assert GpuMonitor(1)._command[-1] == "--id=1"
        monkeypatch.setattr("shutil.which", lambda name: None)
        assert not GpuMonitor().available

    def test_peak_rss(self) -> None:
        peak = peak_rss_bytes()
        assert peak is None or peak > 1_000_000


class TestEnvironment:
    def test_capture(self) -> None:
        env = env_mod.capture_environment(repository=REPO)
        assert {"os", "cpu", "packages", "gpus", "power_source", "git"} <= set(env)
        assert "numpy" in env["packages"] and env["cpu"]

    def test_parse_gpu_query(self) -> None:
        line = "NVIDIA RTX 4050, 580.1, 6141 MiB, 44 W, P8, 210 MHz, 2505 MHz, 405 MHz, 45\n"
        [gpu] = env_mod.parse_gpu_query(line + "truncated, line\n")
        assert gpu["name"] == "NVIDIA RTX 4050" and gpu["power.limit"] == "44 W"

    def test_nvidia_gpus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("shutil.which", lambda name: None)
        assert env_mod.nvidia_gpus() is None
        monkeypatch.setattr("shutil.which", lambda name: "nvidia-smi")

        def ok(*args: Any, **kwargs: Any) -> Any:
            return subprocess.CompletedProcess(args, 0, "a, b, c, d, e, f, g, h, i\n", "")

        def failed(*args: Any, **kwargs: Any) -> Any:
            return subprocess.CompletedProcess(args, 9, "", "no devices")

        def missing(*args: Any, **kwargs: Any) -> Any:
            raise OSError("gone")

        assert env_mod.nvidia_gpus(ok)[0]["name"] == "a"  # type: ignore[index]
        assert env_mod.nvidia_gpus(failed) is None
        assert env_mod.nvidia_gpus(missing) is None

    def test_git_revision(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        replies = iter(
            [
                subprocess.CompletedProcess([], 0, "abc\n", ""),
                subprocess.CompletedProcess([], 0, " M file.py\n", ""),
            ]
        )
        revision = env_mod.git_revision(tmp_path, lambda *a, **k: next(replies))
        assert revision == {"commit": "abc", "dirty": True}
        assert (
            env_mod.git_revision(tmp_path, lambda *a, **k: subprocess.CompletedProcess([], 128))
            is None
        )
        monkeypatch.setattr("shutil.which", lambda name: None)
        assert env_mod.git_revision(tmp_path) is None

    def test_power_source(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")  # the Linux power-supply layout
        assert env_mod.power_source(tmp_path / "missing") == "unknown"
        assert env_mod.power_source(tmp_path) == "unknown"  # no mains supply listed
        mains = tmp_path / "AC"
        mains.mkdir()
        (mains / "type").write_text("Mains\n")
        (mains / "online").write_text("0\n")
        assert env_mod.power_source(tmp_path) == "battery"
        (mains / "online").write_text("1\n")
        assert env_mod.power_source(tmp_path) == "ac"


class TestReports:
    def test_write_load_and_render(self, tmp_path: Path) -> None:
        report = _report(tmp_path)
        json_path, md_path = write_report(report, tmp_path / "reports")
        assert load_report(json_path) == report
        text = md_path.read_text(encoding="utf-8")
        assert "# Benchmark: bench" in text and "`pipeline.latency_s`" in text
        assert "Test GPU, driver 580" in text and "1200 MiB peak" in text
        assert "- Mode: saturated (queue 8 block)" in text and "## Counters" in text

    def test_render_without_gpu(self, tmp_path: Path) -> None:
        report = _report(tmp_path, gpu_monitor=False)
        report["environment"]["git"] = {"commit": "f" * 40, "dirty": True}
        text = render_markdown([report])
        assert "GPU: not sampled" in text and "(dirty tree)" in text

    def test_comparison(self, tmp_path: Path) -> None:
        cpu = _report(tmp_path, label="cpu", gpu_monitor=False)
        cuda = _report(tmp_path, label="cuda")
        text = render_markdown([cpu, cuda])
        assert "| | cpu | cuda |" in text
        assert "| mode | saturated, queue 8 block | saturated, queue 8 block |" in text
        assert "end-to-end latency p95 (ms)" in text
        assert "different machines" not in text
        cuda["environment"]["packages"] = {"numpy": "3"}
        del cuda["latency_s"]["stage.guard.latency_s"]
        text = render_markdown([cpu, cuda])
        assert "different machines" in text and "| - |" in text

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("{not json", "cannot read"),
            ('{"kind": "other"}', "not a visionarch benchmark"),
            (json.dumps({"kind": REPORT_KIND, "schema_version": 99}), "schema 99"),
        ],
    )
    def test_load_errors(self, tmp_path: Path, content: str, message: str) -> None:
        path = tmp_path / "r.json"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError, match=message):
            load_report(path)

    def test_nothing_to_render(self) -> None:
        with pytest.raises(ConfigError, match="no reports"):
            render_markdown([])


class TestCli:
    def _cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        return main(list(args), out=out, err=err), out.getvalue(), err.getvalue()

    def test_run_and_compare(self, tmp_path: Path) -> None:
        config = str(_config(tmp_path))
        reports = tmp_path / "reports"
        for label in ("a", "b"):
            code, out, err = self._cli(
                "bench", "run", config, "--warmup", "2", "--repeat", "1",
                "--observations", "6", "--label", label, "--out", str(reports),
                "--no-gpu-monitor",
            )  # fmt: skip
            assert code == EXIT_OK, err
            assert f"# Benchmark: {label}" in out and "report:" in err
        paths = sorted(str(p) for p in reports.glob("*.json"))
        code, out, _ = self._cli("bench", "compare", *paths)
        assert code == EXIT_OK and "| | a | b |" in out
        target = tmp_path / "compare.md"
        code, _, err = self._cli("bench", "compare", *paths, "--out", str(target))
        assert code == EXIT_OK and target.read_text(encoding="utf-8").startswith("# Benchmark")

    def test_errors(self, tmp_path: Path) -> None:
        code, _, err = self._cli("bench", "run", str(tmp_path / "missing.yaml"))
        assert code == EXIT_CONFIG and "configuration error" in err
        bad = _config(
            tmp_path,
            fallback={"type": "default", "max_retries": 0, "on_exhausted": "abort"},
        )
        data = yaml.safe_load(bad.read_text("utf-8"))
        data["model"]["backend"]["options"] = {"faults": {"raise_on_calls": [2]}}
        bad.write_text(yaml.safe_dump(data), encoding="utf-8")
        code, _, err = self._cli("bench", "run", str(bad), "--no-gpu-monitor")
        assert code == EXIT_ERROR and "InferenceError" in err
