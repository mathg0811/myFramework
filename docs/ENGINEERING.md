# Engineering

Owner of: **design principles** for code, **engineering rules**, **testing**, and **code style**.
Why the project exists is in [`VISION.md`](VISION.md); the structural principles P1–P6, layers, and contracts are in
[`ARCHITECTURE.md`](ARCHITECTURE.md); how work flows (issues, branches, PRs, CI) is in [`WORKFLOW.md`](WORKFLOW.md).

Principles and rules have **stable IDs** (`DP-n`, `ER-n`). Code, docs, and reviews cite the ID, never a position.

---

## 1. Design Principles
Every module is designed against these principles (D-029). Reviews reject code that violates one without a recorded
reason in [`DECISIONS.md`](DECISIONS.md).

| ID | Principle | What it means in practice | Example in the code |
|----|-----------|---------------------------|---------------------|
| **DP-1** | **Invalid states are unrepresentable** | Validate in the constructor; types are immutable; arrays are read-only. Nothing downstream re-validates structure | Result kinds, `Observation`, `freeze_array` |
| **DP-2** | **Fail fast at assembly** | Everything checkable before data flows is checked at assembly (specs, capabilities, required shields), not at frame 10,000 | `ObservationSpec.check_provided`, `require_action_shields`, `BackendConfig` |
| **DP-3** | **Contract vs. plausibility** | A broken contract is an implementation bug → raise (`ContractViolation`). An implausible but valid model output is uncertainty → a guardrail `Verdict`. Models may be wrong; implementations may not | Inverted boxes are legal results; `geometry_sanity` flags them |
| **DP-4** | **Nothing silent** | Every degradation, fallback, refinement, or skipped item leaves a `Verdict`, an error, or a metric with a reason. A requested device/precision that is not what runs raises | `BackendUnavailable`; a non-`PASS` verdict must state reasons |
| **DP-5** | **Depend on contracts, inject implementations** | Modules import `core` contracts only; concrete implementations are chosen by registry name from config and injected; cross-cutting services default to no-ops | Registries, `metrics: Metrics = NULL_METRICS` |
| **DP-6** | **Third-party types never cross a module boundary** | Where a library may be used is set by the dependency tiers in [`AGENTS.md`](../AGENTS.md) §2 | (from M2: one backend module per runtime) |
| **DP-7** | **Pure computation, effects at the edges** | Transforms, post-processing, and guardrail rules are pure, deterministic functions of their inputs; threads, files, devices, and clocks live at the edges | `ImageTransform`, deterministic `FakeBackend` |
| **DP-8** | **Extension = registration + contract suite** | A new backend, result kind, source, or rule is added by registering it and passing the shared contract suite — never by editing existing modules | `RESULT_KINDS` suite fails for kinds without cases |
| **DP-9** | **Persisted data is versioned** | Anything serialized (results, manifests, reports) carries a schema version and is rejected when unsupported | `Result.schema_version` |

## 2. Engineering Rules
| ID | Rule |
|----|------|
| **ER-1** | **Docs first.** A new or changed contract is written in `contracts/` before or in the same PR as the code, together with its contract tests. |
| **ER-2** | **Dependency direction.** Imports follow `ARCHITECTURE.md` §2, which names the only imports between modules. `shared/` imports only the standard library and numpy. `inference` never imports `learning` or `data` (P6). Enforced in CI by import-linter (`pyproject.toml`) and `tests/architecture/test_core_dependencies.py` (`core` and `ops`: stdlib + numpy only). |
| **ER-3** | **Errors come from the taxonomy.** Raise subclasses of `VisionArchError` ; never a bare `Exception`. |
| **ER-4** | **Windows compatibility.** Assume `multiprocessing` spawn; use `pathlib`; never hand-parse paths or URIs (`urllib.parse` + `url2pathname` for `file:` URIs); make CUDA DLL search paths explicit; prefer Python tooling over shell scripts. |
| **ER-5** | **Incremental delivery.** Skeleton → contracts → fake implementation → real implementation. One PR = one concern. |
| **ER-6** | **Vectorize hot paths.** Per-frame and per-detection work uses numpy on whole arrays; Python loops over detections or keypoints hold the GIL and block other threads. |

## 3. Testing
| Kind | Location | Purpose |
|------|----------|---------|
| Contract | `tests/contracts/` | One shared suite per contract; every implementation must pass it (DP-8) |
| Unit | `tests/unit/<package>/` | Module behaviour, edge cases, error paths |
| Architecture | `tests/architecture/` | Architecture gates with a frozen baseline ([README](../tests/architecture/README.md)) and the `core` allowlist |
| Integration | `tests/integration/` | CLI and pipeline with a real source, configuration errors, runtime errors |
| System, SIL | `tests/system/sil/` | The assembled application on the shipped demo configs, fake models |
| System, training | `tests/system/train/` | The `learning` module with real PyTorch; its own CI job, excluded by default |
| System, HIL | `tests/system/hil/` | Tests that need an NVIDIA GPU or fetched model files; the only place where a skip is allowed |
| Workspace packages | `packages/<name>/tests/` | Tests of `visionarch-data` / `visionarch-train`; one shared root config (no `conftest.py` there: its module name would clash with `tests/conftest.py`) |

Current contract suites — a new implementation joins by adding a case or factory, nothing else:

| Suite | Covers | How to add an implementation |
|-------|--------|------------------------------|
| `test_result_contract.py` | Every registered result kind: valid instances round-trip through JSON, each broken invariant raises | Add a `KindCase` to `CASES` (the suite fails for kinds without one) |
| `test_backend_contract.py` | Every `InferenceBackend` (fake, fake preset, ONNX Runtime CPU; ONNX Runtime CUDA on the GPU runner): output specs, determinism, input validation, warmup, close, no silent device fallback | Add a factory to `BACKEND_FACTORIES`, or to `GPU_BACKEND_FACTORIES` in `tests/system/hil/test_gpu_backend_contract.py` for GPU-only cases |
| `test_observation_contract.py` | Observations and modalities: read-only zero-copy pixels, spec checks | — |
| `test_io_contract.py` | Every source: read before open fails, ids strictly increase, one clock, streams match `SourceInfo`, `None` at the end, reopen restarts. Every sink: write / flush / idempotent close | Add a factory to `SOURCE_FACTORIES` or `SINK_FACTORIES` |

Rules:
- **Every feature PR ships its tests.** Coverage gates (branch coverage, D-026): whole package ≥ 80 %, `visionarch.shared.core` ≥ 90 %.
- **CI never needs a GPU.** Pipelines are tested with `FakeBackend`; its `FaultPlan` injects NaN, exceptions, and latency to
  reproduce entries of [`FAILURE_MODES.md`](FAILURE_MODES.md). GPU tests are marked `gpu` and excluded by default.
- **Reuse the public test doubles** in `visionarch.apps.testing` (`ListSource`, `MemorySink`, `ScriptedModel`) instead of
  writing new fakes; production code never imports them (import-linter contract). Keypoint failures are injected with
  its `pose_track`, `spike_keypoint`, `stretch_bone`, and `mirror_left_right`: one injection test per failure mode.
- **Tests are deterministic.** Fixed seeds, no wall-clock assertions except lower bounds, no network.
- **No third-party media or model files in the repository.** Test videos and ONNX models are generated at test time
  (`make_video`, `make_onnx` fixtures).
- **Every test carries its layer marker**: `unit`, `contract`, `integration`, `sil`, or `hil` (`pytestmark` at the top of the file).
  A skip outside `tests/system/hil/` fails the `TEST_INTEGRITY` gate.
- Resource markers: `gpu` (GPU runner), `model` (needs fetched model files; skips when missing), `slow`. `gpu` and `hil` are
  excluded by default;
  `--strict-markers` rejects unknown ones. The GPU workflow fetches `yolox-nano` and runs `gpu or model`.

## 4. Code Style
Configured in `pyproject.toml`; CI fails on any violation. Commands: [`ENVIRONMENT.md` §3](ENVIRONMENT.md#3-toolchain).
- Formatting and linting: ruff, line length 100 (rule sets include bugbear, pyupgrade, naming, docstrings, pathlib).
  Ignored with reasons in `pyproject.toml`: `D105`, `D107`, `N818`.
- Type checking: mypy **strict for the whole package and tests** (D-025); relax per module only with a recorded reason.
- Docstrings: Google style on every public module, class, and function; constructor arguments are documented in the class docstring.
- Registries: register classes with `REGISTRY.add(name, Cls)` after the class body (current code; the target is `ARCHITECTURE.md` §6).
- Components that report metrics take `metrics: Metrics = NULL_METRICS` as a keyword-only argument (current code).
- **Registered components are configurable**: every constructor parameter has a type hint that YAML values can be
  validated against (str, numbers, bools, enums, tuples, lists, dicts). Services are injected, never configured:
  `metrics` for every component, a loaded `backend` for task models (current code; the target is `ARCHITECTURE.md` §6).
