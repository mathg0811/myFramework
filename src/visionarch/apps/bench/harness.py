"""Run a pipeline config several times and measure latency, throughput, and memory.

Method (kept stable, because reports are compared across runs):

- every repetition builds a fresh runner from the same config (models are loaded again, so a
  repetition is independent of the previous one);
- the first ``warmup`` samples of every timing and the first ``warmup`` records are excluded (lazy
  initialization, CUDA kernel selection, caches);
- timings come from the metrics the components already record (stage, model, backend, and the
  end-to-end ``pipeline.latency_s``); samples of all repetitions are pooled for percentiles;
- throughput is measured at the sink: records per second between the end of warm-up and the last
  record of the repetition.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from visionarch.adapters.telemetry.memory import InMemoryMetrics, Sample
from visionarch.apps.bench.environment import capture_environment
from visionarch.apps.bench.report import REPORT_KIND, REPORT_SCHEMA_VERSION
from visionarch.apps.bench.system import GpuMonitor, peak_rss_bytes
from visionarch.apps.build import build_runner
from visionarch.apps.config.loader import load_config
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.io import ResultRecord


@dataclass(frozen=True, kw_only=True)
class BenchOptions:
    """How a benchmark runs.

    Attributes:
        warmup: Samples and records excluded at the start of every repetition.
        repeat: Number of measured repetitions.
        observations: Observations per repetition (``None``: the config's
            ``runner.max_observations``, else until the source ends).
        gpu_monitor: Sample GPU memory, power, and clocks with ``nvidia-smi`` when available.
        label: Name of this run in reports and comparisons (default: the config file name).
    """

    warmup: int = 10
    repeat: int = 3
    observations: int | None = None
    gpu_monitor: bool = True
    label: str = ""

    def __post_init__(self) -> None:
        if self.warmup < 0 or self.repeat < 1:
            raise ConfigError(f"need warmup >= 0 and repeat >= 1, got {self.warmup}, {self.repeat}")
        if self.observations is not None and self.observations <= self.warmup + 1:
            raise ConfigError(
                f"observations ({self.observations}) must exceed warmup + 1 ({self.warmup + 1})"
            )


class ThroughputProbe:
    """A sink that records when each record arrives and which models produced it."""

    def __init__(self) -> None:
        self.arrivals: list[float] = []
        self.model_ids: set[str] = set()

    def write(self, record: ResultRecord) -> None:
        """Note the arrival time."""
        self.arrivals.append(time.perf_counter())
        self.model_ids.add(record.model_id)

    def flush(self) -> None:
        """Nothing buffered."""

    def close(self) -> None:
        """Nothing to release."""


MonitorFactory = Callable[[], GpuMonitor]


def run_benchmark(
    config_path: str | Path,
    options: BenchOptions = BenchOptions(),
    *,
    monitor: MonitorFactory = GpuMonitor,
    environment: Callable[[], dict[str, Any]] = capture_environment,
) -> dict[str, Any]:
    """Measure the pipeline described by ``config_path`` and return a versioned report.

    Raises:
        ConfigError: If the config is invalid or a repetition yields too few records to measure.
        VisionArchError: If a repetition fails (benchmarks never hide failures).
    """
    path = Path(config_path)
    config = load_config(path)
    limit = options.observations or config.runner.max_observations
    repetitions: list[dict[str, Any]] = []
    pooled: dict[str, list[float]] = {}
    gpu: list[dict[str, float | int]] = []
    model_ids: set[str] = set()
    for index in range(options.repeat):
        metrics = InMemoryMetrics()
        probe = ThroughputProbe()
        runner = build_runner(config, metrics=metrics, extra_sinks=[probe])
        sampler = monitor() if options.gpu_monitor else None
        if sampler is not None:
            with sampler:
                summary = runner.run(limit)
            if (sampled := sampler.summary()) is not None:
                gpu.append(sampled)
        else:
            summary = runner.run(limit)
        arrivals = probe.arrivals[options.warmup :]
        if len(arrivals) < 2:
            raise ConfigError(
                f"repetition {index}: {summary.records} records, need more than warmup + 1 "
                f"({options.warmup + 1}) to measure"
            )
        model_ids |= probe.model_ids
        for key, values in _timings(metrics.samples).items():
            pooled.setdefault(key, []).extend(values[options.warmup :])
        repetitions.append(
            {
                "records": summary.records,
                "dropped": summary.dropped,
                "wall_time_s": summary.wall_time_s,
                "throughput_fps": (len(arrivals) - 1) / (arrivals[-1] - arrivals[0]),
                "verdicts": summary.verdicts,
                "fallbacks": summary.fallbacks,
                "counts": _counts(metrics.samples),
            }
        )
    throughputs = [rep["throughput_fps"] for rep in repetitions]
    return {
        "kind": REPORT_KIND,
        "schema_version": REPORT_SCHEMA_VERSION,
        "label": options.label or path.stem,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "path": path.as_posix(),
            "sha256": _sha256(path),
            "source": config.source.type,
            "realtime": bool(config.source.kwargs.get("realtime", False)),
            "queue_size": config.runner.queue_size,
            "queue_policy": config.runner.policy,
        },
        "options": asdict(options),
        "model_ids": sorted(model_ids),
        "environment": environment(),
        "repetitions": repetitions,
        "throughput_fps": {
            "mean": float(np.mean(throughputs)),
            "min": float(np.min(throughputs)),
            "max": float(np.max(throughputs)),
        },
        "latency_s": {key: _stats(values) for key, values in sorted(pooled.items()) if values},
        "memory": {"peak_rss_bytes": peak_rss_bytes(), "gpu": _merge_gpu(gpu)},
    }


def _counts(samples: Sequence[Sample]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for sample in samples:
        if sample.kind == "count":
            key = _key(sample.name, sample.tags)
            totals[key] = totals.get(key, 0) + int(sample.value)
    return dict(sorted(totals.items()))


def _timings(samples: Sequence[Sample]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for sample in samples:
        if sample.kind == "timing":
            grouped.setdefault(_key(sample.name, sample.tags), []).append(sample.value)
    return grouped


def _key(name: str, tags: Mapping[str, str]) -> str:
    if not tags:
        return name
    return f"{name}{{{','.join(f'{k}={v}' for k, v in sorted(tags.items()))}}}"


def _stats(values: Sequence[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    p50, p95, p99 = np.percentile(data, [50, 95, 99])
    return {
        "n": float(data.size),
        "mean": float(data.mean()),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(data.max()),
    }


def _merge_gpu(samples: Sequence[Mapping[str, float | int]]) -> dict[str, float] | None:
    if not samples:
        return None
    total = sum(int(s["samples"]) for s in samples)

    def weighted(key: str) -> float:
        return sum(float(s[key]) * int(s["samples"]) for s in samples) / total

    return {
        "samples": float(total),
        "memory_used_first_mib": float(samples[0]["memory_used_first_mib"]),
        "memory_used_peak_mib": max(float(s["memory_used_peak_mib"]) for s in samples),
        "power_mean_w": weighted("power_mean_w"),
        "power_max_w": max(float(s["power_max_w"]) for s in samples),
        "utilization_mean_pct": weighted("utilization_mean_pct"),
        "clock_sm_mean_mhz": weighted("clock_sm_mean_mhz"),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
