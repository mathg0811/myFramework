# ADR-0003: Target architecture — a small framework over replaceable modules

- Status: **Draft**. Agreed by the developer, 2026-12-29: §1, the module map (§3), the split rules (§4), and the
  framework lock (§7.1). Proposed: everything else
- This file is the **only owner of the target design** until approval. It always holds the latest agreed result: a
  changed point is rewritten here, not added beside the old one
- PR 109 is kept as an unverified early record; its layout and pilot are not the target
- Existing contracts, architecture, and code are reference only for this ADR; data licences and consent
  (`DATA_POLICY.md`) still bind
- No production code changes before the contracts are complete and approved
- Background: [conformance review 2026-12-29](../reviews/2026-12-29.md)

## 1. Direction from the developer
1. The framework is the **top-level structure of a system of applications**, designed top down. What sits below a
   contract may be an external library, a separate application, or a small temporary module.
2. The central contracts stay fixed; everything below them is replaceable.
3. The design covers three scenarios: **A** video analysis (volleyball first), **B** real-time multi-model perception
   (multi-head, ensembles), **C** closed-loop robotics (simulator or ROS, world model).
4. It covers the lifecycle from data collection to a deployable application or API, with a small codebase of its own.
5. **PyTorch is the standard inside training and models.** Contracts and configuration depend on no AI framework, but
   convert to and from them easily. A useful external config format may be borrowed; a dependency on it may not.
6. Inside a module, external libraries may be used freely. Only its inputs, outputs, and data contracts are independent.
7. Models that cannot be exported get their own adapter behind the same contract.
8. Projects live in isolated spaces inside this repository. They use a locked framework and request changes through
   issues.
9. After approval, implementation runs in one continuous effort. It stops when initial development and operation are
   possible, or when a contract change is unavoidable and no other work remains.

## 2. System view

```text
             contracts + assembly (own code, no AI framework)
  ┌────────┬──────────┬───────────┬──────────────┬────────────┐
  data ──▶ models ──▶ training ──▶ evaluation ──▶ optimization ──▶ inference
   ▲                                    gate            gate          │
   │                                                                  ▼
   │                 input ──▶ execution: predict ▶ safety ▶ reasoning ▶ output / action
   │                   ▲                                          │         │
   │                   └──────── environment (scenario C) ◀───────┼─────────┘
   └──────────── cases worth labelling ◀──────────────────────────┘
                                                         serving wraps execution as an app or API
```

## 3. Module map
**Own**: written here. **Adopt**: an external library behind an adapter. **Split candidate**: may become its own
application later.

| Module | Boundary functions (draft) | External candidates | Verdict |
|--------|----------------------------|---------------------|---------|
| `contracts` | Types, error types, validation, versioning, serialization | numpy; JSON Schema for the serialized form | Own |
| `assembly` | `load_config`, `build`, `register` | pydantic | Own, thin |
| `data` | `ingest`, `select`, `label`, `split`, `load` | CVAT, Label Studio, FiftyOne, DVC, Hugging Face `datasets` | Adopt; split candidate |
| `models` | `build_model`, `compose_heads`, `ensemble`, `predict_next_state` | PyTorch, torchvision, timm, Transformers, segmentation-models-pytorch | Adopt; own the composition |
| `training` | `fit`, `resume`, `track` | Lightning or Accelerate, Optuna, MLflow or W&B | Adopt |
| `evaluation` | `evaluate`, `benchmark`, `compare`, `gate` | TorchMetrics, pycocotools, TrackEval | Adopt metrics; own the gates |
| `optimization` | `export`, `quantize`, `verify_parity` | `torch.export`, ONNX, torchao, NVIDIA Model Optimizer | Adopt; own the parity check |
| `inference` | `load`, `infer`, `close` | ONNX Runtime, TensorRT, OpenVINO, ExecuTorch, native PyTorch | Adopt, one adapter each |
| `execution` | `run`, `step`, `stop` (open and closed loop, deadlines) | ROS 2 executors for C; Ray for scale-out | Own, thin |
| `reasoning` | `update_state`, `track`, `analyze` | Supervision, Roboflow Trackers | Adopt trackers; own the contract |
| `safety` | `check`, `shield`, `fallback`, `combine_uncertainty` | Torch-Uncertainty (training side) | Own |
| `io` | `read`, `write`, `act`, `reset` | OpenCV, PyAV, ROS 2, MuJoCo, Gymnasium, MCAP, Rerun | Adopt; ROS bridge is a split candidate |
| `serving` | `serve`, `health` | FastAPI, BentoML, LitServe | Adopt |
| `telemetry` | `count`, `time`, `log` | OpenTelemetry, Prometheus client | Adopt |

**Checked on PyPI, 2026-12-29** (latest release and declared licence; not a legal review, and not tried in code):

| Finding | Consequence |
|---------|-------------|
| Every Python package named above except those listed below declares a permissive licence or ships under one per its classifiers, and released in 2026 | Usable as candidates |
| `faster-coco-eval`, `torchao`, `torchrl`, and `rerun-sdk` declare no licence in the metadata | Check the repository before adoption |
| `pycocotools`: last release 2025-12-15 | Stable format; acceptable |
| `mmpose`: last release 2024-07-12; `albumentations`: 2025-05-27 | Not as a new foundation |
| `ultralytics`: AGPL-3.0 | Excluded, as before (D-005) |
| `lerobot` and `av` need Python 3.12 or newer; this repository supports 3.11 | Own environment, or raise the minimum version |
| ROS 2 `rclpy` is not on PyPI | Own environment; connect through messages, not imports |
| TensorRT and the CVAT server were not checked | Check before adoption |

## 4. When to adopt, split, or write
Checked in this order:
1. **Adopt** when an external library clearly provides it and is a market standard, with a compatible licence and
   active maintenance.
2. **Split** into its own application and repository when at least two hold: useful without this framework; conflicting
   dependencies or environment; its own release cycle; its own interface or server. Connect by versioned files or an
   API, never shared imports.
3. **Write a small module** otherwise, behind the same contract, so it can be replaced later.

Each module's contract names its candidates and the reason for the choice.

## 5. Contracts to define

| Contract | Carries | Crosses |
|----------|---------|---------|
| `Observation` | Timestamped streams: images, depth, joint states, text | io → execution, data |
| `Prediction` | Named outputs per head, with uncertainty and source model | inference → safety, reasoning |
| `State` | Estimated or predicted world state, time, horizon, uncertainty | reasoning, world model → policy |
| `Action` | Proposed command, action space, validity time | model → safety shield → io |
| `Verdict` | Accept, flag, or reject, with reasons | safety → everything downstream |
| `DatasetVersion` | Samples, labels, splits, licence, hashes | data → training, evaluation |
| `ModelArtifact` | Files, input / output specification, runtime, lineage | training → optimization → inference |
| `EvaluationReport` | Metrics, conditions, baseline, gate result | evaluation → optimization, serving |
| `RunRecord` | Config, versions, environment, produced artifacts | every stage |

**Contract rules**
- Dependencies: the standard library and numpy only. No PyTorch, ONNX, or ROS type crosses a module boundary.
- Every contract that leaves a process has a versioned serialized form.
- Converters live in the module that uses the external type, never in `contracts`.
- An ensemble returns a normal `Prediction`, so callers cannot tell one model from several.
- A model's composition is internal; its heads appear only as named outputs.

### 5.1 Errors and logging
Neither is a new module. What every module must share is in `contracts`; what is done with it has one owner.

| Concern | Owner | Rule |
|---------|-------|------|
| Error types | `contracts` | One small hierarchy, grouped by what the caller can do: retry, degrade, or stop |
| Conversion of library errors | Each adapter | An external exception never crosses a module boundary; the original is kept as the cause |
| Reaction to an error | `safety` | The fallback policy chooses retry, switch, last good result, empty result, or stop |
| Carrying out the reaction | `execution` | The only place that retries, switches, or stops a run |
| Diagnostic log lines | Every module | Python's standard `logging`; modules never configure handlers |
| Metrics and structured events | Interface in `contracts`, implementation in `telemetry` | Injected by `assembly`; a module never imports `telemetry` |
| Log format, destinations, alerts | `telemetry`, set up by `assembly` or `serving` | One setup per process |

- An error is a failure to produce a result; a `Verdict` judges a result that exists. They are not mixed.
- No module drops an error silently: it raises, or it records an event and says what it did instead.
- Failure of a metrics or log exporter never stops a run; it is counted and reported at the end.

## 6. Configuration
- One schema of our own, independent of external tools: `type` selects an implementation, the other keys configure it.
- An adapter converts it to the library's native form (for example, Trainer arguments).
- Library-specific settings sit under that adapter's own key and are validated by the adapter, so changing the library
  changes one section.
- Selection, wiring, and values only. Logic is code.

## 7. Isolated project spaces

```text
src/visionarch/            framework: contracts, assembly, own modules, adapters
projects/<name>/
  pyproject.toml, lock     own dependencies and environment
  configs/                 assembly and domain values
  src/<package>/           project-only algorithms, loaded as plugins
  tests/  reports/
```

- A project depends on the framework; neither the framework nor another project imports it.
- A project loads its code through configuration as plugins. Domain values are never framework defaults.
- Project code moves into the framework only when a second project needs it.
- Each project has its own lock file. A shared uv workspace resolves all members together, so projects with conflicting
  dependencies could not coexist in one.
- The framework's tests pass with `projects/` removed.
- **Contract trial**: before approval, throwaway fakes run scenarios A, B, and C through the contracts outside
  production code. After approval they may stay as an isolated project that guards the contracts.

### 7.1 Framework lock
While a project is developed, the framework is fixed for it.
- **Pinned version**: the project's lock file names a framework release. A path dependency on `src/` would follow every
  edit, so it is not used; the project installs a tagged version.
- **No framework edits from project work**: a pull request changes either one project or the framework, never both.
  CI checks it.
- **Change request**: a missing or wrong framework feature becomes an issue labelled `framework-request`. It states the
  need, why a plugin or adapter cannot meet it, which contract it touches, and which scenarios it serves.
- **While waiting**: the project may use a small workaround in its own space, linked to the issue and removed when the
  request is released.
- **Upgrade**: the framework changes in its own pull request and release; each project then upgrades on its own, after
  its tests pass.
- The lock starts with the first framework release built from this design.

## 8. Path to approval
1. Module map (§3) and split rules (§4) — agreed 2026-12-29
2. Contract details (§5), checked on paper against A, B, and C
3. Contract trial with fakes; corrections
4. Developer approval; decision rows, `VISION.md`, and `ARCHITECTURE.md` updated
5. Implementation in one continuous effort, with verification and gates
