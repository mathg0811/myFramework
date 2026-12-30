# ADR-0003: Reasons for the target architecture

- Status: **Draft**, accepted together with [`ARCHITECTURE.md`](../ARCHITECTURE.md) and the contracts
- A record of reasons, candidates, and rejected alternatives, for reference only. The architecture itself is defined in
  `ARCHITECTURE.md`, details in the contracts, active rules in `AGENTS.md` and `.agents/`
- Existing contracts, architecture, and code are reference only for the target design; data licences and consent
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

## 2. External candidates
**Own**: written here. **Adopt**: an external library behind an adapter. **Split candidate**: may become its own
application later. The developer agreed on the units on 2026-12-29. `contracts` became the layer `shared/`; `io` and
`telemetry` became adapters; `assembly` and `serving` became apps; the other eight are modules.

| Unit | External candidates | Verdict |
|------|---------------------|---------|
| `contracts` | numpy; JSON Schema for the serialized form | Own |
| `assembly` | pydantic | Own, thin |
| `data` | CVAT, Label Studio, FiftyOne, DVC, Hugging Face `datasets` | Adopt; split candidate |
| `learning` | PyTorch, torchvision, timm, Transformers, segmentation-models-pytorch; Lightning or Accelerate, Optuna | Adopt; own the composition |
| `evaluation` | TorchMetrics, pycocotools, TrackEval | Adopt metrics; own the gates |
| `optimization` | ONNX Runtime tools, NVIDIA Model Optimizer | Adopt; own the parity check |
| `inference` | ONNX Runtime, TensorRT, OpenVINO, ExecuTorch, native PyTorch | Adopt, one adapter each |
| `execution` | ROS 2 executors for C; Ray for scale-out | Own, thin |
| `reasoning` | Supervision, Roboflow Trackers | Adopt trackers; own the contract |
| `safety` | Torch-Uncertainty (training side) | Own |
| `io` | OpenCV, PyAV, ROS 2, MuJoCo, Gymnasium, MCAP, Rerun | Adopt; ROS bridge is a split candidate |
| `serving` | FastAPI, BentoML, LitServe | Adopt |
| `telemetry` | OpenTelemetry, Prometheus client | Adopt |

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

## 3. Splitting into separate applications
The developer wants large parts to become applications of their own, so that this repository stays small. The criteria are
in [`ARCHITECTURE.md`](../ARCHITECTURE.md) §5.1.

## 4. Why models and training are one module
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

## 5. Main choices

| Choice | Reason |
|--------|--------|
| A prediction is a set of named heads of known kinds | One type serves a single model, a multi-head model, a cascade, and an ensemble |
| `State` uses the same heads as `Prediction`, plus a horizon | A world model and an analyzer produce the same thing |
| An actuator accepts only a `ShieldedAction` | A proposal of a model can never reach a device unchecked |
| A step says whether its prediction is new, held, or missing; only new ones change memory | A held result must not look like a motionless person (`LEGACY_INVENTORY.md` C1 - C4) |
| `safety` chooses the reaction to an error, `execution` carries it out | One place each to change policy and mechanics |
| Problems that do not stop a run are verdicts, counted by `execution` | No other module needs a metrics interface |
| A training job is one document | The same job runs here or in the cloud |
| Export belongs to `learning`, optimization starts from the exported file | Keeps PyTorch in one module |
| The order of model building is code in an app, with a saved state, not an agent or a workflow engine | Repeatable, and it survives waiting for people and remote machines |
| Only a person releases a model | A gate can reject, it cannot approve |
| Data types that an adapter receives are shared types | Adapters never import modules |

Rejected: a generic pipeline graph configured in YAML. Three scenarios need one fixed order of steps, and a graph language
would grow into a framework of its own.

## 6. How the framework lock could be enforced (proposed)
The rule itself is in `AGENTS.md` §2. Proposed mechanics, starting with the first release built from this design:
- the project's lock file names a tagged framework release, because a path dependency on `src/` follows every edit;
- CI rejects a pull request that changes both a project and the framework;
- change requests carry the label `framework-request` and state the need, why a plugin cannot meet it, and the contract
  touched;
- a workaround in the project's own space is linked to its issue and removed after the release.
