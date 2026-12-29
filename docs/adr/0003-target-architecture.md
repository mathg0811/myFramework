# ADR-0003: Target architecture — a small framework over replaceable modules

- Status: **Draft**. Agreed by the developer, 2026-12-29: §1, the module map (§3), and the split criteria (§4).
  Proposed: everything else
- This file holds the design proposal and its rationale, **no active rules**. Active rules are in `AGENTS.md`, `.agents/`, and
  `contracts/`; accepted parts of this design move into the contracts
- A changed point is rewritten here, not added beside the old one
- Existing contracts, architecture, and code are reference only for this ADR; data licences and consent
  (`DATA_POLICY.md`) still bind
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
6. Inside a module, external libraries may be used; its inputs, outputs, and data contracts stay independent. The tiers in
   `AGENTS.md` §2 make this precise.
7. Models that cannot be exported get their own adapter behind the same contract.
8. Projects live in isolated spaces inside this repository. They use a locked framework and request changes through
   issues.
9. After approval, implementation runs in one continuous effort. It stops when initial development and operation are
   possible, or when a contract change is unavoidable and no other work remains.

## 2. System view

```text
             contracts + assembly (own code, no AI framework)
  ┌────────┬──────────┬───────────┬──────────────┬────────────┐
  data ──▶ learning ──────────▶ evaluation ──▶ optimization ──▶ inference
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
| `learning` | `build_model`, `fit`, `resume`, `package_artifact` (draft; composition of encoders, heads, ensembles, and world models is internal) | PyTorch, torchvision, timm, Transformers, segmentation-models-pytorch; Lightning or Accelerate, Optuna | Adopt; own the composition |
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

## 4. When to split into a separate application
An external library is preferred when it is a market standard with a compatible licence and active maintenance. Otherwise a
part becomes its own application and repository when at least two hold: useful without this framework; conflicting
dependencies or environment; its own release cycle; its own interface or server. It connects through versioned files or an
API, never shared imports. Anything else is a small module behind the same contract.

### 4.1 Why models and training are one module
Agreed by the developer, 2026-12-29. The reason is cohesion, not a simpler adapter:
- a model definition and its training settings are always used and changed together (heads, losses, frozen layers, weights);
- external model libraries hand over a model as a training framework object, so a boundary between the two would have to
  expose PyTorch;
- the useful boundary is after training: other modules need the finished model, not how it was made;
- a remote training job needs both at once: model and training settings are submitted as one bundle (developer).

`learning` is therefore the single owner of PyTorch inside modules (Tier 3).

| Concern | Where |
|---------|-------|
| `ModelSpec`: backbone, heads, weights source, named inputs and outputs | Part of the `learning` contract; copied into the `ModelArtifact` |
| `TrainSpec`: data version, losses, optimizer, schedule, frozen parts | Part of the `learning` contract; refers to a `ModelSpec`; stays out of inference |
| Training job: `ModelSpec`, `TrainSpec`, data version, code version, environment | Part of the `learning` contract, serializable; the same job runs locally or in the cloud and returns a `ModelArtifact` |
| Submitting a job to a cloud service | An adapter, one per service; checks that the data may leave the machine (`DATA_POLICY.md`) |
| Loading external weights | An adapter, because it is external I/O |
| An external backbone (for example a YOLO-family model) with own heads | Inside `learning`; seen from outside only as named outputs |
| Native PyTorch inference | A runtime adapter beside ONNX Runtime, reading a `ModelArtifact` |
| Combining several finished models at run time | Outside `learning`: it works on `Prediction`s |

Rejected: separate `models` and `training` modules. Their contract would expose PyTorch objects or duplicate them in
neutral types. Reconsider if a second training framework is needed or if model definitions gain users outside training.

## 5. Contracts to define

| Contract | Carries | Crosses |
|----------|---------|---------|
| `Observation` | Timestamped streams: images, depth, joint states, text | io → execution, data |
| `Prediction` | Named outputs per head, with uncertainty and source model | inference → safety, reasoning |
| `State` | Estimated or predicted world state, time, horizon, uncertainty | reasoning, world model → policy |
| `Action` | Proposed command, action space, validity time | model → safety shield → io |
| `Verdict` | Accept, flag, or reject, with reasons | safety → everything downstream |
| `DatasetVersion` | Samples, labels, splits, licence, hashes | data → learning, evaluation |
| `ModelArtifact` | Files, input / output specification, runtime, lineage | learning → optimization → inference |
| `EvaluationReport` | Metrics, conditions, baseline, gate result | evaluation → optimization, serving |
| `RunRecord` | Config, versions, environment, produced artifacts | every stage |

**Proposed contract conventions** (move to `contracts/_shared.md` on approval)
- Every contract that leaves a process has a versioned serialized form.
- Converters live in the module that uses the external type, never in `contracts`.
- An ensemble returns a normal `Prediction`, so callers cannot tell one model from several.
- A model's composition is internal; its heads appear only as named outputs.

### 5.1 Errors and logging
**Proposed**; moves to `contracts/_shared.md` on approval. Neither is a new module. What every module must share is in `contracts`; what is done with it has one owner.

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

- Each project has its own lock file. A shared uv workspace resolves all members together, so projects with conflicting
  dependencies could not coexist in one.
- The framework's tests pass with `projects/` removed.
- **Contract trial**: before approval, throwaway fakes run scenarios A, B, and C through the contracts outside
  production code. After approval they may stay as an isolated project that guards the contracts.

### 7.1 How the framework lock could be enforced (proposed)
The rule itself is in `AGENTS.md` §2. Proposed mechanics, starting with the first release built from this design:
- the project's lock file names a tagged framework release, because a path dependency on `src/` follows every edit;
- CI rejects a pull request that changes both a project and the framework;
- change requests carry the label `framework-request` and state the need, why a plugin cannot meet it, and the contract
  touched;
- a workaround in the project's own space is linked to its issue and removed after the release.

## 8. Path to approval
1. Module map (§3) and split criteria (§4) — agreed 2026-12-29
2. Contract details (§5), checked on paper against A, B, and C
3. Contract trial with fakes; corrections
4. Developer approval; decision rows, `VISION.md`, and `ARCHITECTURE.md` updated
5. Implementation in one continuous effort, with verification and gates
