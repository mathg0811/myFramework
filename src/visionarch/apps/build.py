"""Build a runnable pipeline from a config (``pipeline`` may use ``config``; not the reverse)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from visionarch.apps.config.assemble import build_components
from visionarch.apps.config.loader import load_config
from visionarch.apps.config.schema import PipelineConfig
from visionarch.modules.guardrails.chain import GuardChain
from visionarch.modules.pipeline.queue import QueuePolicy
from visionarch.modules.pipeline.runner import Runner, RunnerOptions, RunSummary
from visionarch.shared.core.io import ResultSink
from visionarch.shared.core.metrics import NULL_METRICS, Metrics


def build_runner(
    config: PipelineConfig,
    *,
    metrics: Metrics = NULL_METRICS,
    extra_sinks: Sequence[ResultSink] = (),
) -> Runner:
    """Assemble a :class:`Runner`; sinks created before an assembly failure are closed again.

    ``extra_sinks`` are appended to the configured sinks (the benchmark harness uses one as a
    throughput probe).
    """
    components = build_components(config, metrics=metrics)
    sinks = [*components.sinks, *extra_sinks]
    settings = components.runner
    try:
        return Runner(
            source=components.source,
            model=components.model,
            guard=GuardChain(components.guardrails, components.shields, metrics=metrics),
            sinks=sinks,
            fallback=components.fallback,
            fallback_model=components.fallback_model,
            analyzers=components.analyzers,
            options=RunnerOptions(
                queue_size=settings.queue_size,
                policy=QueuePolicy(settings.policy),
                history_size=settings.history_size,
                max_consecutive_source_errors=settings.max_consecutive_source_errors,
            ),
            metrics=metrics,
        )
    except BaseException:
        for sink in sinks:
            sink.close()
        raise


def run_config(path: str | Path, *, metrics: Metrics = NULL_METRICS) -> RunSummary:
    """Load, assemble, and run the pipeline described by the YAML file at ``path``."""
    config = load_config(path)
    return build_runner(config, metrics=metrics).run(config.runner.max_observations)
