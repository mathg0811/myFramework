"""Runner: assembles and runs the threaded pipeline (`docs/ARCHITECTURE.md` §3).

    source ──Q──▶ predict ──Q──▶ guard ──Q──▶ sink

Each stage runs in its own thread behind a bounded queue. The runner checks everything it can at
assembly (DP-2), times every stage itself, turns inference failures into fallback actions with
verdicts (DP-4), and stops all threads promptly when any stage hits a fatal error.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from visionarch.core.errors import (
    ConfigError,
    ContractViolation,
    InferenceError,
    SourceError,
    VisionArchError,
)
from visionarch.core.guard import (
    FallbackAction,
    FallbackPolicy,
    GuardContext,
    HistoryEntry,
    Verdict,
    VerdictLevel,
    require_action_shields,
)
from visionarch.core.io import ObservationSource, ResultRecord, ResultSink
from visionarch.core.metrics import NULL_METRICS, Metrics
from visionarch.core.model import TaskModel, VerdictSource
from visionarch.core.results import Prediction, Result
from visionarch.guardrails.chain import GuardChain
from visionarch.pipeline.packet import Packet
from visionarch.pipeline.queue import BoundedQueue, EndOfStream, QueuePolicy

FALLBACK_RULE: Final = "fallback"
MAX_ATTEMPTS: Final = 5
"""Hard cap on predict attempts per observation, whatever the fallback policy says."""

_JOIN_TIMEOUT_S: Final = 30.0
"""Grace period for each stage to stop after a failure."""
_POLL_S: Final = 0.1


@dataclass(frozen=True, kw_only=True)
class RunnerOptions:
    """Pipeline tuning.

    Attributes:
        queue_size: Capacity of every inter-stage queue.
        policy: Backpressure policy (``BLOCK`` for files, D-004).
        history_size: Previous predictions per source given to temporal guardrails.
        max_consecutive_source_errors: Abort after this many consecutive ``SourceError``s
            (FM-IN-01).
    """

    queue_size: int = 8
    policy: QueuePolicy = QueuePolicy.BLOCK
    history_size: int = 8
    max_consecutive_source_errors: int = 10

    def __post_init__(self) -> None:
        if self.queue_size < 1 or self.history_size < 0 or self.max_consecutive_source_errors < 0:
            raise ConfigError(f"invalid runner options: {self}")


@dataclass(kw_only=True)
class RunSummary:
    """What happened during a run.

    Attributes:
        observations: Observations read from the source.
        records: Records delivered to the sinks.
        source_errors: Items the source failed to produce.
        dropped: Items discarded by queue policies.
        verdicts: ``"<rule_id>:<level>"`` → count.
        fallbacks: Fallback action → count.
        wall_time_s: Total run time.
        stage_latency_s: Stage → ``{"p50", "p95", "max"}`` seconds.
    """

    observations: int = 0
    records: int = 0
    source_errors: int = 0
    dropped: int = 0
    verdicts: dict[str, int] = field(default_factory=dict)
    fallbacks: dict[str, int] = field(default_factory=dict)
    wall_time_s: float = 0.0
    stage_latency_s: dict[str, dict[str, float]] = field(default_factory=dict)


class Runner:
    """A configured pipeline, ready to run once.

    Args:
        source: Observation source.
        model: Task model.
        guard: Guard chain (rules and action shields).
        sinks: Result sinks.
        fallback: Reaction to inference failures.
        fallback_model: Model to switch to on ``SWITCH_BACKEND`` (same outputs, e.g. FP32 on CPU).
        options: Queue and stage options.
        metrics: Metrics sink, also used for stage timings and queue depths.

    Raises:
        ConfigError: If the components cannot work together (checked before anything runs).
    """

    def __init__(
        self,
        *,
        source: ObservationSource,
        model: TaskModel,
        guard: GuardChain,
        sinks: Sequence[ResultSink],
        fallback: FallbackPolicy,
        fallback_model: TaskModel | None = None,
        options: RunnerOptions | None = None,
        metrics: Metrics = NULL_METRICS,
    ) -> None:
        model.input_spec.check_provided(source.info.streams)
        require_action_shields(model.output_spec, guard.shields)
        if fallback_model is not None:
            if dict(fallback_model.output_spec) != dict(model.output_spec):
                raise ConfigError("fallback model must declare the same outputs as the model")
            fallback_model.input_spec.check_provided(source.info.streams)
        if not sinks:
            raise ConfigError("a pipeline needs at least one sink")
        self._source = source
        self._model = model
        self._fallback_model = fallback_model
        self._guard = guard
        self._sinks = tuple(sinks)
        self._fallback = fallback
        self._options = options or RunnerOptions()
        self._metrics = metrics
        self._stop = threading.Event()
        self._error_lock = threading.Lock()
        self._error: BaseException | None = None
        self._summary = RunSummary()
        self._latencies: dict[str, list[float]] = {}
        self._used = False

    # ------------------------------------------------------------------ public API

    def run(self, max_observations: int | None = None) -> RunSummary:
        """Run until the source ends, ``max_observations`` are read, or a stage fails.

        Raises:
            VisionArchError: The first fatal error of any stage, after all threads have stopped.
        """
        if self._used:
            raise ConfigError("a Runner runs once; build a new one")
        self._used = True
        opts = self._options
        make: Callable[[str], BoundedQueue[Packet]] = lambda name: BoundedQueue(  # noqa: E731
            name, opts.queue_size, self._stop, policy=opts.policy, metrics=self._metrics
        )
        to_predict, to_guard, to_sink = make("predict"), make("guard"), make("sink")
        queues = (to_predict, to_guard, to_sink)
        stages = [
            ("source", lambda: self._source_stage(to_predict, max_observations)),
            ("predict", lambda: self._predict_stage(to_predict, to_guard)),
            ("guard", lambda: self._guard_stage(to_guard, to_sink)),
            ("sink", lambda: self._sink_stage(to_sink)),
        ]
        start = time.perf_counter()
        self._source.open()
        try:
            threads = [
                threading.Thread(target=self._guarded(fn), name=f"visionarch-{name}", daemon=True)
                for name, fn in stages
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                # A run may take as long as its source lasts; the timeout bounds only shutdown,
                # once a stage has failed and every stage was told to stop.
                while thread.is_alive() and not self._stop.is_set():
                    thread.join(_POLL_S)
                thread.join(_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    self._fail(VisionArchError(f"stage {thread.name} did not stop"))
        finally:
            self._close_all()
        self._summary.wall_time_s = time.perf_counter() - start
        self._summary.dropped = sum(q.dropped for q in queues)
        self._summary.stage_latency_s = {
            stage: {
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "max": float(np.max(values)),
            }
            for stage, values in self._latencies.items()
            if values
        }
        if self._error is not None:
            raise self._error
        return self._summary

    # ------------------------------------------------------------------ stages

    def _source_stage(self, out: BoundedQueue[Packet], limit: int | None) -> None:
        consecutive = 0
        last_id: int | None = None
        try:
            while not self._stop.is_set() and (limit is None or self._summary.observations < limit):
                began = time.perf_counter()
                try:
                    obs = self._source.read()
                except SourceError:
                    consecutive += 1
                    self._summary.source_errors += 1
                    self._metrics.count("source.errors")
                    if consecutive > self._options.max_consecutive_source_errors:
                        raise SourceError(
                            f"{consecutive} consecutive source errors; aborting"
                        ) from None
                    continue
                if obs is None:
                    break
                consecutive = 0
                if last_id is not None and obs.obs_id <= last_id:
                    raise ContractViolation(
                        f"source produced obs_id {obs.obs_id} after {last_id}; ids must increase"
                    )
                last_id = obs.obs_id
                self._summary.observations += 1
                packet = Packet(observation=obs, born_s=time.perf_counter())
                self._timed("source", packet, began)
                out.put(packet)
        finally:
            out.put_end()

    def _predict_stage(self, inp: BoundedQueue[Packet], out: BoundedQueue[Packet]) -> None:
        last_good: Prediction = {}
        while True:
            item = inp.get()
            if item is None:
                return
            if isinstance(item, EndOfStream):
                out.put_end()
                return
            began = time.perf_counter()
            prediction = self._predict(item)
            if prediction is not None:
                last_good = prediction
            else:
                prediction = last_good  # USE_LAST_GOOD
            item.predictions = dict(prediction)
            self._timed("predict", item, began)
            out.put(item)

    def _guard_stage(self, inp: BoundedQueue[Packet], out: BoundedQueue[Packet]) -> None:
        history: dict[str, deque[HistoryEntry]] = {}
        while True:
            item = inp.get()
            if item is None:
                return
            if isinstance(item, EndOfStream):
                out.put_end()
                return
            began = time.perf_counter()
            obs = item.observation
            past = history.setdefault(obs.source_id, deque(maxlen=self._options.history_size))
            ctx = GuardContext(observation=obs, model_id=item.model_id, history=tuple(past))
            accepted, verdicts = self._guard.apply(item.predictions, ctx)
            item.predictions = accepted
            item.verdicts.extend(verdicts)
            if self._options.history_size:
                past.append(HistoryEntry(obs_id=obs.obs_id, t=obs.t, prediction=accepted))
            self._timed("guard", item, began)
            out.put(item)

    def _sink_stage(self, inp: BoundedQueue[Packet]) -> None:
        while True:
            item = inp.get()
            if item is None or isinstance(item, EndOfStream):
                return
            began = time.perf_counter()
            record = ResultRecord(
                obs_id=item.observation.obs_id,
                source_id=item.observation.source_id,
                t=item.observation.t,
                model_id=item.model_id,
                predictions=item.predictions,
                verdicts=tuple(item.verdicts),
                timings_s=item.timings_s,
                observation=item.observation,
            )
            for sink in self._sinks:
                sink.write(record)
            self._timed("sink", None, began)
            self._metrics.timing("pipeline.latency_s", time.perf_counter() - item.born_s)
            self._summary.records += 1
            for verdict in item.verdicts:
                key = f"{verdict.rule_id}:{verdict.level}"
                self._summary.verdicts[key] = self._summary.verdicts.get(key, 0) + 1

    # ------------------------------------------------------------------ inference + fallback

    def _predict(self, packet: Packet) -> Prediction | None:
        """Run the active model with fallback. ``None`` means: use the last good prediction."""
        obs = packet.observation
        self._model.input_spec.validate(obs)
        for _ in range(MAX_ATTEMPTS):
            packet.model_id = self._model.model_id
            try:
                [prediction] = self._model.predict([obs])
            except InferenceError as error:
                action = FallbackAction(self._fallback.on_error(error, obs))
                self._record_fallback(packet, error, action)
                if action is FallbackAction.RETRY:
                    continue
                if action is FallbackAction.SWITCH_BACKEND:
                    if self._fallback_model is None:
                        raise ConfigError(
                            "fallback policy chose SWITCH_BACKEND, "
                            "but no fallback model is configured"
                        ) from error
                    self._model, self._fallback_model = self._fallback_model, None
                    continue
                if action is FallbackAction.USE_LAST_GOOD:
                    return None
                if action is FallbackAction.EMIT_EMPTY:
                    return {}
                raise
            self._check_prediction(prediction)
            if isinstance(self._model, VerdictSource):
                [internal] = self._model.take_verdicts()
                packet.verdicts.extend(internal)
            return prediction
        self._record_fallback(
            packet,
            InferenceError(f"gave up after {MAX_ATTEMPTS} attempts"),
            FallbackAction.EMIT_EMPTY,
        )
        return {}

    def _check_prediction(self, prediction: Mapping[str, Result]) -> None:
        spec = self._model.output_spec
        if set(prediction) != set(spec):
            raise ContractViolation(
                f"model {self._model.model_id!r} returned outputs {sorted(prediction)}, "
                f"declared {sorted(spec)}"
            )
        for name, result in prediction.items():
            if result.kind != spec[name]:
                raise ContractViolation(
                    f"output {name!r} is {result.kind!r}, declared {spec[name]!r}"
                )

    def _record_fallback(
        self, packet: Packet, error: InferenceError, action: FallbackAction
    ) -> None:
        recovered = action in (
            FallbackAction.RETRY,
            FallbackAction.SWITCH_BACKEND,
            FallbackAction.USE_LAST_GOOD,
        )
        packet.verdicts.append(
            Verdict(
                level=VerdictLevel.FLAGGED if recovered else VerdictLevel.REJECTED,
                rule_id=FALLBACK_RULE,
                output="*",
                reasons=(f"{type(error).__name__}: {error}", f"action={action}"),
            )
        )
        self._summary.fallbacks[str(action)] = self._summary.fallbacks.get(str(action), 0) + 1
        self._metrics.count("pipeline.fallbacks", action=str(action), error=type(error).__name__)

    # ------------------------------------------------------------------ plumbing

    def _timed(self, stage: str, packet: Packet | None, began: float) -> None:
        elapsed = time.perf_counter() - began
        if packet is not None:  # the sink stage runs after its record is built
            packet.timings_s[stage] = elapsed
        self._latencies.setdefault(stage, []).append(elapsed)
        self._metrics.timing(f"stage.{stage}.latency_s", elapsed)

    def _guarded(self, fn: Callable[[], None]) -> Callable[[], None]:
        def wrapper() -> None:
            try:
                fn()
            except BaseException as exc:  # every failure stops the whole pipeline, never silently
                self._fail(exc)

        return wrapper

    def _fail(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = exc
        self._stop.set()

    def _close_all(self) -> None:
        errors: list[BaseException] = []
        for close in (self._source.close, *(s.close for s in self._sinks)):
            try:
                close()
            except Exception as exc:  # close everything, report the first failure
                errors.append(exc)
        if errors:
            self._fail(errors[0])
