"""Failure-injection report: how well a guardrail configuration catches catalogued failures (M5).

Synthetic, reproducible tracks (one to three people walking, with keypoint noise) run through the
configured guard chain the way the guard stage runs them (history with timestamps). Clean tracks
give the **false-alarm rate** per frame; each scenario injects one failure from
``docs/FAILURE_MODES.md`` into a copy of a clean track at a random frame and measures the
**detection rate** (any non-passing verdict on that frame), which rules caught it, and the guard
chain's **latency** per frame.

Synthetic tracks isolate the guardrails from the model; the same report over real clips with
injected failures follows when annotated data exists (M3).
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from visionarch.apps.bench.injection import (
    mirror_left_right,
    pose_result,
    spike_keypoint,
    stretch_bone,
)
from visionarch.apps.config.assemble import build_guardrails
from visionarch.apps.config.loader import load_config
from visionarch.modules.guardrails.chain import GuardChain
from visionarch.shared.core.errors import ConfigError
from visionarch.shared.core.guard import GuardContext, Guardrail, HistoryEntry, VerdictLevel
from visionarch.shared.core.observation import Image, Observation
from visionarch.shared.core.results import KeypointsResult
from visionarch.shared.core.types import Timestamp

FAILURE_REPORT_KIND = "visionarch.failure_report"
FAILURE_REPORT_SCHEMA_VERSION = 1
OUTPUT = "pose"
Rng = np.random.Generator
Injector = Callable[[KeypointsResult, Rng], KeypointsResult]

# COCO-17 limbs as (joint, end): upper / lower arms and legs
_LIMBS = ((5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16))


@dataclass(frozen=True, kw_only=True)
class FailureOptions:
    """Parameters of the synthetic suite.

    Attributes:
        trials: Tracks per scenario (and clean tracks for the false-alarm rate).
        frames: Frames per track.
        fps: Frame rate of the tracks.
        noise: Keypoint noise, standard deviation as a fraction of body height.
        seed: Seed of every random choice.
        history_size: History the guard stage keeps (as ``runner.history_size``).
    """

    trials: int = 200
    frames: int = 12
    fps: float = 25.0
    noise: float = 0.005
    seed: int = 0
    history_size: int = 8

    def __post_init__(self) -> None:
        if self.trials < 1 or self.frames < 4 or self.fps <= 0 or self.noise < 0:
            raise ConfigError("failure suite: trials >= 1, frames >= 4, fps > 0, noise >= 0")


def _spike(result: KeypointsResult, rng: Rng) -> KeypointsResult:
    height = float(result.boxes[0, 3] - result.boxes[0, 1])
    angle = rng.uniform(0, 2 * np.pi)
    distance = rng.uniform(0.4, 1.0) * height
    keypoint = int(rng.integers(0, result.points.shape[1]))
    return spike_keypoint(
        result, 0, keypoint, distance * float(np.cos(angle)), distance * float(np.sin(angle))
    )


def _stretch(result: KeypointsResult, rng: Rng) -> KeypointsResult:
    joint, end = _LIMBS[int(rng.integers(0, len(_LIMBS)))]
    return stretch_bone(result, 0, joint, end, float(rng.uniform(1.8, 2.5)))


def _mirror(result: KeypointsResult, rng: Rng) -> KeypointsResult:
    return mirror_left_right(result, 0)


def _mixed(result: KeypointsResult, rng: Rng) -> KeypointsResult:
    """A second skeleton overlapping person 0, assembled from both people's keypoints."""
    box = result.boxes[0]
    height = float(box[3] - box[1])
    shift = rng.uniform(0.1, 0.25) * height
    other = pose_result([(float(box[0]) + shift, float(box[1]), height)])
    mixed = other.points[0].copy()
    mixed[11:] = result.points[0, 11:]  # legs of person 0 under the other's upper body
    points = np.concatenate([result.points, mixed[None]]).astype(np.float32)
    return KeypointsResult(
        stream=result.stream,
        skeleton=result.skeleton,
        boxes=np.concatenate([result.boxes, other.boxes]),
        box_scores=np.concatenate([result.box_scores, other.box_scores]),
        points=points,
        point_scores=np.concatenate([result.point_scores, other.point_scores]),
        valid=np.concatenate([result.valid, other.valid]),
    )


@dataclass(frozen=True)
class Scenario:
    """One injected failure."""

    id: str
    failure_modes: tuple[str, ...]
    inject: Injector


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("keypoint_spike", ("FM-PE-07", "FM-PE-04"), _spike),
    Scenario("stretched_limb", ("FM-PE-05",), _stretch),
    Scenario("left_right_swap", ("FM-PE-06",), _mirror),
    Scenario("mixed_people", ("FM-PE-08",), _mixed),
)


def random_track(rng: Rng, options: FailureOptions) -> list[KeypointsResult]:
    """One to three people walking at up to 4 body heights per second, with keypoint noise."""
    people = int(rng.integers(1, 4))
    heights = rng.uniform(80, 300, people)
    starts = [
        (float(i * 400 + rng.uniform(0, 50)), float(rng.uniform(0, 100))) for i in range(people)
    ]
    speeds = rng.uniform(-4, 4, people)
    track = []
    for f in range(options.frames):
        t = f / options.fps
        frame = pose_result(
            [(x + speeds[i] * heights[i] * t, y, heights[i]) for i, (x, y) in enumerate(starts)]
        )
        noise = rng.normal(0, options.noise, frame.points.shape) * heights[:, None, None]
        track.append(
            KeypointsResult(
                stream=frame.stream,
                skeleton=frame.skeleton,
                boxes=frame.boxes,
                box_scores=frame.box_scores,
                points=(frame.points + noise).astype(np.float32),
                point_scores=frame.point_scores,
                valid=frame.valid,
            )
        )
    return track


def run_track(
    chain: GuardChain, track: Sequence[KeypointsResult], fps: float, history_size: int
) -> tuple[list[list[str]], list[float]]:
    """Guard every frame like the guard stage; return non-passing rule ids and seconds per frame."""
    history: deque[HistoryEntry] = deque(maxlen=history_size)
    fired: list[list[str]] = []
    seconds: list[float] = []
    pixels = np.zeros((2, 2, 3), np.uint8)
    for f, result in enumerate(track):
        t = Timestamp(round(f * 1e9 / fps), "synthetic")
        obs = Observation(
            obs_id=f, source_id="synthetic", t=t, streams={"cam0": Image(t=t, pixels=pixels)}
        )
        ctx = GuardContext(observation=obs, model_id="synthetic", history=tuple(history))
        began = time.perf_counter()
        accepted, verdicts = chain.apply({OUTPUT: result}, ctx)
        seconds.append(time.perf_counter() - began)
        fired.append([v.rule_id for v in verdicts if v.level is not VerdictLevel.PASS])
        if history_size:
            history.append(HistoryEntry(obs_id=f, t=t, prediction=accepted))
    return fired, seconds


def run_failure_suite(
    guards: Sequence[Guardrail],
    options: FailureOptions = FailureOptions(),
    *,
    scenarios: Sequence[Scenario] = SCENARIOS,
) -> dict[str, Any]:
    """Measure false alarms on clean tracks and detection per scenario; returns the report body."""
    chain = GuardChain(list(guards))
    rng = np.random.default_rng(options.seed)
    clean_frames = clean_alarms = 0
    alarms_by_rule: dict[str, int] = {}
    seconds: list[float] = []
    tracks = [random_track(rng, options) for _ in range(options.trials)]
    for track in tracks:
        fired, spent = run_track(chain, track, options.fps, options.history_size)
        seconds += spent
        clean_frames += len(fired)
        clean_alarms += sum(1 for rules in fired if rules)
        for rules in fired:
            for rule in set(rules):
                alarms_by_rule[rule] = alarms_by_rule.get(rule, 0) + 1
    results = []
    for scenario in scenarios:
        detected = 0
        by_rule: dict[str, int] = {}
        for track in tracks:
            at = int(rng.integers(2, options.frames))
            injected = list(track)
            injected[at] = scenario.inject(track[at], rng)
            fired, spent = run_track(chain, injected, options.fps, options.history_size)
            seconds += spent
            if fired[at]:
                detected += 1
                for rule in set(fired[at]):
                    by_rule[rule] = by_rule.get(rule, 0) + 1
        results.append(
            {
                "id": scenario.id,
                "failure_modes": list(scenario.failure_modes),
                "trials": options.trials,
                "detected": detected,
                "detection_rate": detected / options.trials,
                "by_rule": dict(sorted(by_rule.items())),
            }
        )
    return {
        "guardrails": [g.rule_id for g in guards],
        "options": asdict(options),
        "false_alarms": {
            "frames": clean_frames,
            "frames_with_alarm": clean_alarms,
            "rate": clean_alarms / clean_frames,
            "by_rule": dict(sorted(alarms_by_rule.items())),
        },
        "scenarios": results,
        "guard_latency_s": {
            "mean": float(np.mean(seconds)),
            "p95": float(np.percentile(seconds, 95)),
        },
    }


def failure_report(config_path: str | Path, options: FailureOptions) -> dict[str, Any]:
    """Run the suite with the guardrails of a pipeline config (no model is loaded)."""
    path = Path(config_path)
    guards = build_guardrails(load_config(path))
    if not guards:
        raise ConfigError(f"{path} configures no guardrails")
    body = run_failure_suite(guards, options)
    return {
        "kind": FAILURE_REPORT_KIND,
        "schema_version": FAILURE_REPORT_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "path": path.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
        **body,
    }


def render_failure_report(report: dict[str, Any]) -> str:
    """Markdown summary."""
    opts = report["options"]
    alarms = report["false_alarms"]
    latency = report["guard_latency_s"]
    lines = [
        "# Failure-injection report (synthetic tracks)",
        "",
        f"- Config: `{report['config']['path']}` (sha256 `{report['config']['sha256'][:12]}`)",
        f"- Guardrails: {', '.join(f'`{g}`' for g in report['guardrails'])}",
        f"- Method: {opts['trials']} tracks x {opts['frames']} frames at {opts['fps']:g} fps, "
        f"keypoint noise {opts['noise']:g} x height, seed {opts['seed']}",
        "",
        "| scenario | failure modes | detection rate | caught by |",
        "|---|---|---:|---|",
    ]
    for s in report["scenarios"]:
        rules = ", ".join(f"`{r}` {n}" for r, n in s["by_rule"].items()) or "-"
        lines.append(
            f"| {s['id']} | {', '.join(s['failure_modes'])} | {s['detection_rate']:.1%} | {rules} |"
        )
    by_rule = ", ".join(f"`{r}` {n}" for r, n in alarms["by_rule"].items()) or "none"
    lines += [
        "",
        f"- **False alarms**: {alarms['rate']:.2%} of clean frames "
        f"({alarms['frames_with_alarm']} / {alarms['frames']}; {by_rule})",
        f"- **Guard latency** per frame: mean {latency['mean'] * 1e6:.0f} µs, "
        f"p95 {latency['p95'] * 1e6:.0f} µs",
        "",
    ]
    return "\n".join(lines)
