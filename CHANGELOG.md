# Changelog

All notable changes to `visionarch`. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/) — breaking interface changes are allowed during `0.x` and are listed
under **Changed**. Each release closes a milestone of [`docs/ROADMAP.md`](docs/ROADMAP.md).

## [Unreleased] — M2 Baseline Inference

### Added
- **Target architecture, provisional (D-064):** eight modules with machine-checked contracts, and the command
  `visionarch-next` with `ingest`, `build`, `build approve`, `run`, `serve`, `evaluate`, and `bench`. It stands beside the
  `visionarch` command. Examples with results: `projects/shapes_demo` and `projects/coco_check`.

### Changed
- **Breaking: import paths.** `src/visionarch/` is split into four layers (D-058): `visionarch.core` and `ops` moved to
  `visionarch.shared`; `runtime`, `io`, and `telemetry` to `visionarch.adapters`; `tasks`, `guardrails`, `analysis`,
  `evaluation`, and `pipeline` to `visionarch.modules`; `cli`, `config`, `bench`, and `testing` to `visionarch.apps`;
  `visionarch.pipeline.build` to `visionarch.apps.build`. `visionarch.__version__` is now
  `visionarch.apps.version.__version__`. The `visionarch` command, config files, and behavior are unchanged.

## [0.1.0] — 2026-11-30 · M1 Core Skeleton

First runnable framework: a YAML config assembles a threaded pipeline that reads video or synthetic frames,
runs a (fake) detector, applies guardrails and fallbacks, and writes JSON lines — on Linux and Windows CI.

### Added
- **Core contracts** (`visionarch.core`, stdlib + numpy only): `Observation` with typed streams and
  `ObservationSpec`; open, registered result kinds (`detections`, `keypoints`, `regression`, `text`, `action`) with
  constructor-enforced invariants and versioned JSON; `ActionSpace`; skeleton registry (`coco17`); backend, task
  model, I/O, guardrail, action-shield, and fallback contracts; `Metrics` contract; error taxonomy; registries.
- **Pipeline**: bounded queues with explicit backpressure policies, source → predict → guard → sink threads,
  assembly checks, fallback actions recorded as verdicts, prompt shutdown on fatal errors, run summary with
  per-stage latency.
- **Guardrails**: guard chain with mandatory action shields, default fallback policy, `confidence_floor`.
- **Configuration**: versioned YAML schema, assembly through registries with constructor-level validation,
  injected metrics and backends, built-in plugins.
- **Components**: `FakeBackend` with fault injection, `FakeDetector`, letterbox geometry, `VideoFileSource`
  (OpenCV headless, optional `video` extra), `SyntheticSource`, `JsonLinesSink`, `InMemoryMetrics`.
- **CLI**: `visionarch run <config> [--max-observations N] [--json]`; example configs in `configs/`.
- **Quality gates**: ruff, mypy strict, import-linter (layers, test doubles, third-party adapters), contract suites,
  coverage ≥ 80 % overall and ≥ 90 % for `core`, CI on Linux and Windows.
