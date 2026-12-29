# Shared Contract Conventions (draft v2)

> Draft for approval. On approval it replaces `contracts/_shared.md`. Changes against the current file are marked **[new]**.

All `contracts/<module>.md` files follow these conventions and do not repeat them.

## 1. Numbers, units, and layouts
- **Time spans:** `float` seconds, suffix `_s`. **[new]** Spans in milliseconds are not used in module contracts.
- **Instants:** **[new]** `Timestamp`: integer nanoseconds plus its `Clock` (`media`, `mono`, `utc`, `sim`). Comparing two
  clocks raises `InvalidInputError`. Integers avoid drift at frame rates such as 29.97 Hz, and the clock is a value,
  so mixing media time with wall time is an error instead of a wrong number.
- **Angles:** radians. **Lengths:** metres (`_m`) or pixels (`_px`). Metric values name their `frame_id`.
- **Pixels:** 0-based, origin top left, x right, y down. Boxes are `xyxy`.
- **Images:** `H x W x 3`, RGB, `uint8`. **Depth:** `H x W`, metres, 0 = unknown.
- **NaN / infinity:** `InvalidInputError` when a shared type is built. **[new]** Two exceptions with an explicit result:
  a model output (`InvalidOutputError`) and an action proposal (`REJECT` verdict of the shield).
- **[new] Arrays are handed over, not copied:** shared types keep a read-only view. The producer stops writing to the
  buffer after handing it over; a source that reuses a buffer copies first.

## 2. Types that cross a boundary
Defined once in `shared/types.py`; the code there is the exact field list. Standard library and `numpy` only.

| Type | Meaning | Rules |
|------|---------|-------|
| `Observation`, `Stream` | Everything sensed for one step | `seq` increases strictly within a `source_id` |
| `Prediction`, `Head`, `Uncertainty` | Named model outputs | Kinds and required arrays below; extra arrays such as `track_id` are allowed |
| `State` | World state from the same heads, now (`horizon_s = 0`) or predicted | A forecast keeps `t` and grows `horizon_s` |
| `Event` | Something between two instants, with measurements | Units in the value names |
| `Verdict` | `accept`, `flag`, `reject` | Everything but `accept` states a reason |
| `Action`, `ActionSpace`, `ShieldedAction` | Proposal, its limits, and the checked command | An actuator accepts only `ShieldedAction` |
| `Step`, `Decision`, `StepRecord` | One step of a run | A held prediction keeps its original time |
| `ModelSpec`, `ModelArtifact` | Model definition, and finished files | The definition travels with the files; `license` and `license_notes` are required by [`DATA_POLICY.md`](../../../docs/DATA_POLICY.md) §1 |
| `Sample`, `Label`, `DatasetVersion` | Data with its rights | Unknown rights count as the strictest |
| `RunRecord`, `EvaluationReport` | Origin of every result | Numbers never travel without their conditions |
| `StreamKind`, `StreamSpec`, `HeadSpec` | Kinds of input, and what a model needs and promises | A `Prediction` has exactly the heads of its `HeadSpec`s |
| `FileRef` | A file by location, SHA-256, and size | Whoever reads it verifies the hash |
| `License` | `open`, `private`, `unknown` | `unknown` counts as `private`; combining takes the strictest |
| `Level`, `StepStatus`, `Reaction` | Values of a verdict, a step, and a fallback | Closed sets; a new value is a contract change |
| `ReviewItem`, `Case`, `OptimizePlan` | Inputs of adapters | Shared because adapters never import modules |

**Head kinds.** N items, K keypoints, C classes, T steps.

| Kind | Required arrays |
|------|-----------------|
| `boxes` | `xyxy_px` N x 4, `score` N, `class_id` N |
| `masks` | `mask` N x H x W, `score` N, `class_id` N |
| `keypoints` | `xy_px` N x K x 2, `score` N x K |
| `keypoints_3d` | `xyz_m` N x K x 3, `score` N x K |
| `classes` | `score` N x C |
| `dense` | `values` H x W x D |
| `vector` | `values`, any shape |
| `tokens` | `token_id` T |
| `<project>.<name>` | Defined by the project; the framework passes it through |

## 3. Errors (`shared/errors.py`)
Every error that crosses a module boundary derives from `VisionArchError`. Types are grouped by what the caller can do.

| Error | Meaning | Reaction |
|-------|---------|----------|
| `InvalidInputError` | The caller passed something outside the contract | Stop |
| `ContractViolationError` | An implementation broke its own contract | Stop |
| `DependencyTimeoutError` | An adapter call missed its time limit | Retry, then degrade |
| `DependencyFailureError` | Transient failure of an adapter | Retry, then degrade |
| `DependencyUnavailableError` **[new]** | A runtime, device, or service cannot start | Switch or stop |
| `InvalidOutputError` **[new]** | A model produced NaN or infinity | Degrade without retry |

- Adapters convert library exceptions and keep the original as the cause. Any other exception is a bug: it is not
  converted, it stops the run, and resources are still released.
- An error means that no result exists. A `Verdict` judges a result that exists. They are never mixed.
- `safety` chooses the reaction; only `execution` carries it out.

## 4. Persistent data
- Files declare `schema_version`. An unknown version raises `InvalidInputError`; values are never guessed.
- `shared/funcs/serialize.py` gives every shared type a neutral JSON form, a way back, and a content hash.

**State file of model building** (`LifecycleState`, written by `apps/lifecycle` after every stage):

| Field | Content |
|-------|---------|
| `stage` | Next stage: `label`, `wait_labels`, `train`, `wait_training`, `optimize`, `evaluate`, `wait_approval`; or the end: `released`, `rejected` |
| `ticket` | Open request to the labelling tool or the training service; empty if none |
| `dataset`, `exported`, `candidate`, `report` | `DatasetVersion`, two `ModelArtifact`s, `EvaluationReport`; null until they exist |
| `verdicts` | Results of the rights check, job check, parity, and gate |

## 5. All modules
- Layers, imports, I/O, and environment access: [`AGENTS.md`](../../../AGENTS.md) §1 and §2.
- Ports are structural (`Protocol`). Identifiers in ports are read-only properties, so a plain attribute satisfies them.
- Logging uses the standard `logging`; modules never configure handlers.
- What went wrong without stopping is returned as a `Verdict`. `execution` counts verdicts through `MetricsPort`, so no
  other module needs a metrics interface.

## 6. Configuration and project parts **[new]**
- Every replaceable part has the same form: `type` selects it, `params` configures it. Unknown keys and types are errors.
- `type` is a name known to the framework, or `<module>:<Name>` inside the package of the active project. Project rules,
  analyzers, codecs, metrics, and adapters enter only this way.
- A configuration selects code that runs, so it is trusted like code. Configurations from strangers are not loaded.
- A model definition and its training settings stand in one experiment file, in the sections `model` and `train`.

```yaml
schema_version: 1
source: {type: video_file, params: {path: match.mp4}}
predict:
  type: cascade
  params: {first: detector@3, second: pose@7, region_head: person, max_regions: 12}
rules:
  - {type: keypoint_speed, params: {max_body_heights_per_s: 15}}
analyzers:
  - {type: tracker, params: {iou: 0.1}}
  - {type: "volleyball_pose.analysis:JumpHeight", params: {min_flight_s: 0.2}}
fallback: {max_attempts: 2, on_transient: hold, hold_max_age_s: 0.2, on_invalid_output: miss, on_unavailable: stop}
sinks: [{type: jsonl, params: {path: out.jsonl}}]
```

Names in the example are illustrations, not decisions.
