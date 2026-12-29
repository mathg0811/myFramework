from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from visionarch.adapters.telemetry.memory import InMemoryMetrics
from visionarch.apps.testing import ListSource, MemorySink, ScriptedModel, image_observation
from visionarch.modules.analysis.tracking import IoUTracker
from visionarch.modules.guardrails.chain import GuardChain
from visionarch.modules.guardrails.fallback import DefaultFallbackPolicy
from visionarch.modules.guardrails.rules.basic import ConfidenceFloor
from visionarch.modules.pipeline.queue import QueuePolicy
from visionarch.modules.pipeline.runner import FALLBACK_RULE, MAX_ATTEMPTS, Runner, RunnerOptions
from visionarch.shared.core import (
    ActionResult,
    AnalysisInput,
    ConfigError,
    ContractViolation,
    DetectionsResult,
    Event,
    EventsResult,
    FallbackAction,
    Image,
    InferenceError,
    InferenceTimeout,
    NumericalInstability,
    Observation,
    ObservationSpec,
    Prediction,
    Result,
    ResultRecord,
    SourceError,
    StreamSpec,
    Text,
    TextResult,
    TracksResult,
    VerdictLevel,
)

pytestmark = pytest.mark.unit


def _runner(
    n: int = 20,
    *,
    model: ScriptedModel | None = None,
    sinks: Sequence[MemorySink] | None = None,
    source: ListSource | None = None,
    guard: GuardChain | None = None,
    fallback: DefaultFallbackPolicy | None = None,
    **kwargs: object,
) -> tuple[Runner, MemorySink, ListSource]:
    sink = MemorySink()
    src = source or ListSource([image_observation(i) for i in range(n)])
    runner = Runner(
        source=src,
        model=model or ScriptedModel(),
        guard=guard or GuardChain(),
        sinks=sinks or [sink],
        fallback=fallback or DefaultFallbackPolicy(),
        **kwargs,  # type: ignore[arg-type]
    )
    return runner, (sinks[0] if sinks else sink), src


def test_every_observation_arrives_once_and_in_order() -> None:
    metrics = InMemoryMetrics()
    runner, sink, source = _runner(50, options=RunnerOptions(queue_size=2), metrics=metrics)
    summary = runner.run()
    assert [r.obs_id for r in sink.records] == list(range(50))
    assert summary.observations == summary.records == 50
    assert summary.dropped == 0
    assert source.opened and source.closed and sink.closed
    assert set(summary.stage_latency_s) == {"source", "predict", "guard", "sink"}
    assert set(sink.records[0].timings_s) == {"source", "predict", "guard"}
    assert len(metrics.values("stage.predict.latency_s")) == 50
    assert sink.records[0].model_id == "scripted@1"


def test_max_observations_and_multiple_sinks() -> None:
    first, second = MemorySink(), MemorySink()
    runner, _, _ = _runner(10, sinks=[first, second])
    summary = runner.run(max_observations=4)
    assert summary.records == 4
    assert len(first.records) == len(second.records) == 4


def test_guardrails_run_and_verdicts_are_counted() -> None:
    guard = GuardChain([ConfidenceFloor(0.5)])
    runner, sink, _ = _runner(4, model=ScriptedModel(scores=(0.9, 0.2)), guard=guard)
    summary = runner.run()
    kept = [len(r.predictions["det"]) for r in sink.records]  # type: ignore[arg-type]
    assert kept == [1, 0, 1, 0]
    assert summary.verdicts == {"confidence_floor:pass": 4}


def test_temporal_history_is_passed_to_guardrails() -> None:
    seen: list[int] = []

    class HistoryProbe:
        rule_id = "probe"
        applies_to = frozenset({"detections"})

        def check(self, output, result, ctx):  # type: ignore[no-untyped-def]
            from visionarch.shared.core import Verdict

            seen.append(len(ctx.history))
            return Verdict(level=VerdictLevel.PASS, rule_id="probe", output=output)

    runner, _, _ = _runner(
        5, guard=GuardChain([HistoryProbe()]), options=RunnerOptions(history_size=2)
    )
    runner.run()
    assert seen == [0, 1, 2, 2, 2]


class TestFallback:
    def test_retry_recovers(self) -> None:
        model = ScriptedModel(failures={3: [InferenceTimeout("slow")]})
        runner, sink, _ = _runner(5, model=model)
        summary = runner.run()
        record = sink.records[3]
        assert "det" in record.predictions
        [verdict] = record.verdicts
        assert verdict.rule_id == FALLBACK_RULE and verdict.level is VerdictLevel.FLAGGED
        assert summary.fallbacks == {"retry": 1}

    def test_numeric_failure_emits_empty(self) -> None:
        model = ScriptedModel(failures={1: [NumericalInstability("nan")]})
        runner, sink, _ = _runner(3, model=model)
        summary = runner.run()
        assert sink.records[1].predictions == {}
        assert sink.records[1].verdicts[0].level is VerdictLevel.REJECTED
        assert summary.fallbacks == {"emit_empty": 1}

    def test_use_last_good(self) -> None:
        model = ScriptedModel(failures={2: [InferenceError("x")]})
        policy = DefaultFallbackPolicy(max_retries=0, on_exhausted=FallbackAction.USE_LAST_GOOD)
        runner, sink, _ = _runner(3, model=model, fallback=policy)
        runner.run()
        assert sink.records[2].predictions["det"] is sink.records[1].predictions["det"]

    def test_switch_backend(self) -> None:
        primary = ScriptedModel(
            failures={1: [NumericalInstability("fp16 overflow")]}, model_id="fp16"
        )
        backup = ScriptedModel(model_id="fp32")
        policy = DefaultFallbackPolicy(on_numerical=FallbackAction.SWITCH_BACKEND)
        runner, sink, _ = _runner(3, model=primary, fallback=policy, fallback_model=backup)
        runner.run()
        assert [r.model_id for r in sink.records] == ["fp16", "fp32", "fp32"]

    def test_switch_without_backup_is_fatal(self) -> None:
        model = ScriptedModel(failures={0: [NumericalInstability("nan")]})
        policy = DefaultFallbackPolicy(on_numerical=FallbackAction.SWITCH_BACKEND)
        runner, _, _ = _runner(3, model=model, fallback=policy)
        with pytest.raises(ConfigError, match="no fallback model"):
            runner.run()

    def test_abort_reraises(self) -> None:
        from visionarch.shared.core import BackendUnavailable

        model = ScriptedModel(failures={1: [BackendUnavailable("cuda lost")]})
        runner, sink, source = _runner(10, model=model)
        with pytest.raises(BackendUnavailable):
            runner.run()
        assert source.closed and sink.closed

    def test_hard_attempt_cap(self) -> None:
        errors = [InferenceTimeout(str(i)) for i in range(MAX_ATTEMPTS + 1)]
        model = ScriptedModel(failures={0: errors})
        runner, sink, _ = _runner(1, model=model, fallback=DefaultFallbackPolicy(max_retries=99))
        runner.run()
        assert sink.records[0].predictions == {}
        assert len(sink.records[0].verdicts) == MAX_ATTEMPTS + 1


class TestSourceErrors:
    def test_isolated_errors_are_skipped_and_counted(self) -> None:
        source = ListSource([image_observation(i) for i in range(5)], errors={1, 3})
        runner, sink, _ = _runner(source=source)
        summary = runner.run()
        assert summary.source_errors == 2
        assert [r.obs_id for r in sink.records] == list(range(5))

    def test_too_many_consecutive_errors_abort(self) -> None:
        source = ListSource([image_observation(i) for i in range(5)], errors=range(1, 10))
        runner, _, _ = _runner(
            source=source, options=RunnerOptions(max_consecutive_source_errors=3)
        )
        with pytest.raises(SourceError, match="consecutive"):
            runner.run()

    def test_non_increasing_ids_are_a_contract_violation(self) -> None:
        source = ListSource([image_observation(1), image_observation(1)])
        runner, _, _ = _runner(source=source)
        with pytest.raises(ContractViolation, match="ids must increase"):
            runner.run()


class TestAssemblyChecks:
    def test_missing_stream(self) -> None:
        with pytest.raises(ConfigError, match="required stream 'cam1'"):
            _runner(model=ScriptedModel(stream="cam1"))

    def test_action_output_without_shield(self) -> None:
        model = ScriptedModel()
        model.output_spec = {"act": ActionResult.kind}
        with pytest.raises(ConfigError, match="no ActionShield"):
            _runner(model=model)

    def test_fallback_model_must_match(self) -> None:
        with pytest.raises(ConfigError, match="same outputs"):
            _runner(fallback_model=ScriptedModel(output="other"))

    def test_needs_a_sink_and_runs_once(self) -> None:
        with pytest.raises(ConfigError, match="at least one sink"):
            Runner(
                source=ListSource([image_observation(0)]),
                model=ScriptedModel(),
                guard=GuardChain(),
                sinks=[],
                fallback=DefaultFallbackPolicy(),
            )
        runner, _, _ = _runner(1)
        runner.run()
        with pytest.raises(ConfigError, match="runs once"):
            runner.run()

    def test_invalid_options(self) -> None:
        with pytest.raises(ConfigError):
            RunnerOptions(queue_size=0)


class TestContractBreachesStopThePipeline:
    def test_undeclared_output(self) -> None:
        class Liar(ScriptedModel):
            def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
                return [{"surprise": TextResult(text="x", finish_reason="stop")} for _ in batch]

        runner, _, _ = _runner(3, model=Liar())
        with pytest.raises(ContractViolation, match="declared"):
            runner.run()

    def test_wrong_kind(self) -> None:
        class WrongKind(ScriptedModel):
            def predict(self, batch: Sequence[Observation]) -> list[Prediction]:
                return [{"det": TextResult(text="x", finish_reason="stop")} for _ in batch]

        runner, _, _ = _runner(3, model=WrongKind())
        with pytest.raises(ContractViolation, match="is 'text', declared 'detections'"):
            runner.run()

    def test_spec_mismatch_is_caught_at_assembly(self) -> None:
        model = ScriptedModel()
        model.input_spec = ObservationSpec(
            (StreamSpec("cam0", Image), StreamSpec("note", Text, required=False))
        )
        obs = image_observation(0)
        bad = Observation(
            obs_id=0,
            source_id="test",
            t=obs.t,
            streams={"cam0": obs.image("cam0"), "note": obs.image("cam0")},
        )
        with pytest.raises(ConfigError, match="model needs Text"):
            _runner(source=ListSource([bad]), model=model)

    def test_observation_breaking_the_spec_at_run_time(self) -> None:
        first = image_observation(0)
        second = image_observation(1, stream="cam1")  # the source changed its streams mid-run
        runner, _, _ = _runner(source=ListSource([first, second]))
        with pytest.raises(ContractViolation, match="no stream 'cam0'"):
            runner.run()

    def test_failing_sink_close_is_reported(self) -> None:
        class BadSink(MemorySink):
            def close(self) -> None:
                raise OSError("disk full")

        runner, _, _ = _runner(2, sinks=[BadSink()])
        with pytest.raises(OSError, match="disk full"):
            runner.run()


def test_drop_policy_accounting() -> None:
    runner, sink, _ = _runner(
        30, options=RunnerOptions(queue_size=1, policy=QueuePolicy.DROP_NEWEST)
    )
    summary = runner.run()
    assert summary.records + summary.dropped == 30
    assert all(isinstance(r, ResultRecord) for r in sink.records)
    assert all(
        isinstance(p, DetectionsResult) for r in sink.records for p in r.predictions.values()
    )


def test_a_run_may_outlast_the_shutdown_grace_period(monkeypatch: pytest.MonkeyPatch) -> None:
    """The join timeout bounds shutdown after a failure, never the length of a healthy run."""
    import time

    from visionarch.modules.pipeline import runner as runner_module

    class SlowSink(MemorySink):
        def write(self, record: ResultRecord) -> None:
            time.sleep(0.02)
            super().write(record)

    monkeypatch.setattr(runner_module, "_JOIN_TIMEOUT_S", 0.05)
    sink = SlowSink()
    runner, _, _ = _runner(10, sinks=[sink])
    summary = runner.run()
    assert summary.records == 10
    assert summary.wall_time_s > 0.05


# ------------------------------------------------------------------ analyze stage (ADR-0002)


class _CountingAnalyzer:
    """Emits one event per observation count, and a closing event on the final observation."""

    analyzer_id = "counting"

    def __init__(self, *, reads: str = "det", kind: str = "detections") -> None:
        self.inputs = {reads: kind}
        self.outputs = {"events": "events"}
        self.seen: list[tuple[int, bool]] = []

    def update(self, item: AnalysisInput) -> Mapping[str, Result]:
        self.seen.append((item.observation.obs_id, item.final))
        t = item.observation.t
        events = (Event(event_type="end", track_id=-1, t_start=t, t_end=t),) if item.final else ()
        return {"events": EventsResult(events=events)}


def test_analyzers_see_every_observation_and_close_on_the_last() -> None:
    analyzer = _CountingAnalyzer()
    tracker = IoUTracker(input="det", input_kind="detections")
    runner, sink, _ = _runner(5, analyzers=[tracker, analyzer])
    summary = runner.run()
    assert [r.obs_id for r in sink.records] == list(range(5))
    assert analyzer.seen == [(0, False), (1, False), (2, False), (3, False), (4, True)]
    assert all(isinstance(r.predictions["tracks"], TracksResult) for r in sink.records)
    assert [len(r.predictions["events"]) for r in sink.records] == [0, 0, 0, 0, 1]  # type: ignore[arg-type]
    assert "analyze" in summary.stage_latency_s
    assert "analyze" in sink.records[0].timings_s


def test_no_analyzers_means_no_analyze_stage() -> None:
    runner, _, _ = _runner(3)
    assert "analyze" not in runner.run().stage_latency_s


def test_analyzer_chain_is_checked_at_assembly() -> None:
    with pytest.raises(ConfigError, match="nothing before it produces"):
        _runner(1, analyzers=[_CountingAnalyzer(reads="pose", kind="keypoints")])
    with pytest.raises(ConfigError, match="already exists"):
        _runner(1, analyzers=[_CountingAnalyzer(), _CountingAnalyzer()])


def test_an_undeclared_analyzer_output_is_fatal() -> None:
    class Wrong(_CountingAnalyzer):
        def update(self, item: AnalysisInput) -> Mapping[str, Result]:
            return {"other": EventsResult()}

    runner, _, _ = _runner(3, analyzers=[Wrong()])
    with pytest.raises(ContractViolation, match="declared"):
        runner.run()


def test_analyzers_follow_one_source() -> None:
    observations = [image_observation(0, source_id="a"), image_observation(1, source_id="b")]
    runner, _, _ = _runner(source=ListSource(observations), analyzers=[_CountingAnalyzer()])
    with pytest.raises(ContractViolation, match="one source"):
        runner.run()
