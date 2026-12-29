# Architecture & Interface Design

> Owner of: extensibility principles (P1–P6), layers and dependency direction, data flow, folder structure,
> core contracts and conventions, guardrail rules, design risks.
> Not here: design principles for code (`DP-n`) and testing → [`ENGINEERING.md`](ENGINEERING.md);
> what is built when → [`ROADMAP.md`](ROADMAP.md); why a decision was made → [`DECISIONS.md`](DECISIONS.md);
> runtime AI failures → [`FAILURE_MODES.md`](FAILURE_MODES.md).
>
> Status: **ACCEPTED**. Changes go through PRs with a doc diff (ER-1).

---

## 1. Extensibility Principles
Adopted by D-014. Each principle is detailed in the relevant section when that module is designed.

| # | Principle | Meaning |
|---|-----------|---------|
| P1 | **Observation, not Frame** | Inputs are timestamped multimodal bundles (N cameras, depth, point clouds, proprioception, text). A single image is just one modality |
| P2 | **Outputs may be actions** | `ActionResult` joins the result union; every action passes a mandatory safety shield (limits, rate limits, workspace bounds). *The model proposes, the system disposes* |
| P3 | **Time is first-class** | Clock domains, multi-sensor synchronization, per-stage deadlines (real-time) vs throughput (offline) |
| P4 | **Open and closed loop** | The runner supports feedback (action → environment → next observation) for robotics; video analysis is open loop |
| P5 | **Location-agnostic compute** | Models are referenced by manifest + URI (local / S3 / GCS); backends may be local or remote; no cloud SDK in `core` |
| P6 | **Training ⟂ inference** | Training and inference meet only at the model-artifact contract (ONNX + manifest + evaluation report). Inference never imports training code |

---

## 2. Layers & Dependency Direction

```
  apps           cli.py                      visionarch run | models | bench, --version
                    │
                 bench/                      benchmark harness: repetitions, probes, versioned reports
                    │
                 build.py                    config → Runner (assembles components, modules, and adapters)
                    │
                 config/                     typed configs → components via registries
                    │
  modules        tasks/ │ guardrails/ │ analysis/ │ evaluation/ │ pipeline/
  adapters       runtime/ │ io/ │ telemetry/
                    │                        (siblings: independent; only pipeline/ uses guardrails/)
  shared         ops/                        pure numpy operations shared by modules (boxes, NMS, affine)
                    │
                 core/                       types, observations, results, Protocols, Metrics,
                                             errors, registries — stdlib + numpy only
```

The four directories `apps/`, `modules/`, `adapters/`, and `shared/` under `src/visionarch/` are the layers of [`AGENTS.md`](../AGENTS.md)
§1 (D-058). Short paths in this document name the package inside its layer: `core/` is `shared/core/`, `runtime/` is
`adapters/runtime/`, `tasks/` is `modules/tasks/`, `config/` is `apps/config/`. `apps/testing/` holds the public test doubles.

Each layer may import only the layers below it; siblings in the module and adapter layers never import each other, except
that `pipeline/` drives `guardrails/`. `tasks/`
depends on the backend *contract* in `core`, never on a concrete backend; cross-cutting services (metrics) are
contracts in `core` whose implementations the pipeline injects. The enforced form of this diagram is the import-linter
contract in `pyproject.toml` (ER-2). The data engine and training packages ([ADR-0001](adr/0001-data-engine-and-training.md)) sit outside this stack: they may use
`visionarch`, and `visionarch` never imports them (P6).

---

## 3. Data Flow (Runtime View)

```
 ObservationSource ──Q──▶ predict ──Q──▶ guard ──Q──▶ [analyze ──Q──▶] sink(s)
  (source thread)        (TaskModel.predict   (GuardChain: rules,   (Analyzer chain:   (ResultRecord →
                          + fallback policy)   action shields)       tracks, events)    JSON lines, ...)
```

- **Analyze stage** (optional, ADR-0002, §5.13): exists only when `analyzers` are configured. It runs the analyzer chain
  on the accepted results of one source and adds their outputs to the record. It holds each packet back by one
  observation, so the last one is analysed with `final=True` and open phases close inside the stream.

- **Stages** (`pipeline/runner.py`, D-032): each runs in its own thread behind a `BoundedQueue`. Pre-processing,
  backend inference, and post-processing happen *inside* the task model, because only the model knows its own
  geometry and generation loop (§5.5). Splitting a model into pipelined pre / infer / post threads is a later
  optimization (M6), added as an optional staged task-model contract — not a change to this flow.
- **Packet** (`pipeline/packet.py`): `{observation, model_id, predictions, verdicts, timings_s}`, filled in stage by
  stage; it never leaves the pipeline. Sinks receive a `ResultRecord` (core type).
- **Queues**: bounded, policy `BLOCK` (default; lossless and deterministic for files), `DROP_OLDEST`, or `DROP_NEWEST`;
  every drop is counted (`queue.<name>.dropped`) and reported in the run summary. The end-of-stream marker is never dropped.
- **Assembly checks** (DP-2): the model's `ObservationSpec` against the source, `require_action_shields`, a fallback
  model's outputs against the primary's, at least one sink.
- **Source errors**: a single `SourceError` skips that item and is counted; too many in a row abort the run (FM-IN-01).
  Non-increasing `obs_id` is a `ContractViolation`.
- **Inference errors**: the `FallbackPolicy` chooses `RETRY`, `SWITCH_BACKEND` (to the configured fallback model),
  `USE_LAST_GOOD`, `EMIT_EMPTY`, or `ABORT`; every failure leaves a `Verdict` with `rule_id = "fallback"` (`FLAGGED` if
  recovered, `REJECTED` if the output was lost). A hard cap of attempts per observation bounds any policy.
  Non-finite backend outputs become `NumericalInstability` at the model boundary (`ensure_finite`, FM-RT-01).
- **Contract breaches** (an undeclared output, a wrong result kind, an observation that breaks the spec) are fatal
  (DP-3): the first fatal error stops every stage promptly, resources are closed, and the error is re-raised.
- **Guard stage**: keeps the last `history_size` accepted predictions per source for temporal rules; `REJECTED`
  outputs are removed before sinks see them.
- **Metrics**: the runner times every stage (`stage.<name>.latency_s`) and queue depth itself, and passes the same
  `Metrics` to components that accept it (§5.8).

### 3.1 Configuration and assembly
A pipeline is described by one versioned YAML file (`config/schema.py`, D-017) and assembled in three steps:
1. **Load** (`config/loader.py`): YAML → `PipelineConfig`; every problem becomes one `ConfigError` naming the key.
2. **Build** (`config/assemble.py`): import the built-in plugins (missing optional dependencies are remembered and
   explained if a component from that module is requested) and the config's `plugins`; for every section, look up
   `type` in the matching registry and validate the other keys against the constructor's type hints (unknown,
   missing, or ill-typed keys fail with their names). Parameters typed `TaskModel` or `list[Guardrail]` take nested
   sections of the same shape, built recursively (composites, §5.11). The assembler **injects** what it owns — `metrics`, and for task
   models the **loaded `backend`** — so these are never configured. A backend is built with nothing but `metrics` and
   receives everything else through `BackendConfig` at `load` (§5.4).
3. **Run** (`apps/build.py`): `Runner` assembly checks (§3), then `run(max_observations)`.

```yaml
version: 1
source: {type: video_file, path: data/match_01.mp4, stride: 2}
model:
  type: fake_detector                      # task model (registry name)
  input_size: [320, 320]
  backend: {type: fake, model_uri: "fake://detector", device: cpu, precision: fp32}
guardrails: [{type: confidence_floor, threshold: 0.3}]
fallback: {type: default, max_retries: 1}
sinks: [{type: jsonl, path: outputs/match_01.jsonl}]
runner: {queue_size: 8, policy: block}
```

> ⚠️ **Design warning 1 — lost preprocessing metadata**: if letterbox scale/pad does not reach post-processing, coordinates are wrong (the most common bug of this kind). Inside a task model, `PreprocessMeta` (an `ImageTransform` per stream) always travels with the batch, and a test verifies the round trip.
>
> ⚠️ **Design warning 2 — the GIL**: Phase 1 is thread-based. onnxruntime `run()` and OpenCV decode/resize release the GIL, so threads suffice. Python-level loops over detections hold the GIL and must be vectorized (ER-6). Windows has no `fork`, making multiprocessing expensive; process separation is a Phase 2 topic.

---

## 4. Folder Structure

```
myFramework/
├── AGENTS.md                     # agent entry point (CLAUDE.md imports it)
├── README.md / README.ko.md
├── pyproject.toml                # src layout; runtime extras cpu | gpu; dev tools as a dependency group
├── docs/
│   ├── *.md                      # VISION, ROADMAP, DECISIONS, ARCHITECTURE, ... (see AGENTS.md)
│   ├── adr/                      # Architecture Decision Records
│   └── troubleshooting/          # incident / fix history
├── src/visionarch/
│   ├── apps/                    # entry points, configuration, assembly, benchmarks
│   │   ├── cli.py                    # entry point
│   │   ├── version.py                # __version__
│   │   ├── build.py                  # config → Runner; run_config(path)
│   │   ├── config/                   # schema.py (pydantic), loader.py (YAML), assemble.py (registries → components)
│   │   ├── bench/                    # benchmark harness (above pipeline, below cli; D-036)
│   │   │   ├── harness.py            #   repetitions, warm-up exclusion, pooled percentiles, sink-side throughput
│   │   │   ├── environment.py        #   OS / CPU / GPU / driver / runtime / power / commit capture
│   │   │   ├── system.py             #   peak RSS, nvidia-smi GPU sampler
│   │   │   ├── report.py             #   versioned JSON report, Markdown (single run or comparison)
│   │   │   ├── injection.py          #   keypoint failure injectors (also re-exported by testing/)
│   │   │   ├── failures.py           #   failure-injection report: detection / false-alarm rates, guard latency (D-044)
│   │   │   └── accuracy.py           #   a pipeline config scored on a COCO keypoints dataset (eval coco)
│   │   └── testing/                  # public test doubles (ListSource, MemorySink, ScriptedModel); never imported by production code
│   ├── modules/                 # domain logic; contracts/<module>.md arrives per module in Phase R2
│   │   ├── tasks/                    # per-task pre/post-processing + TaskModel assembly
│   │   │   ├── fake_detector.py      #   detector over the fake://detector tensor contract (CI, demos)
│   │   │   ├── detection/            #   yolox.py (official ONNX export: top-left letterbox, grid decode, NMS), coco.py
│   │   │   ├── common/               #   letterbox.py (alignment, interpolation, NCHW tensor), precision.py (model_id tag)
│   │   │   ├── pose/                 #   rtmpose.py (affine crops, SimCC decoding), top_down.py (composite, §5.11)
│   │   │   ├── segmentation/         #   (planned)
│   │   │   └── vlm/                  #   (planned) includes generation loop
│   │   ├── guardrails/
│   │   │   ├── rules/                #   basic.py (detections), pose.py (persons, keypoints), pose_temporal.py (D-043)
│   │   │   ├── chain.py              #   GuardChain: rules + action shields
│   │   │   └── fallback.py           #   DefaultFallbackPolicy
│   │   ├── analysis/                 # analyzers: reasoning across frames after the guard (ADR-0002)
│   │   │   ├── tracking.py           #   iou_tracker: constant-velocity IoU tracking (FM-PE-10 limit)
│   │   │   ├── flight.py             #   flight_phases: take-off / landing, world and gravity-fit heights (ADR-0002 S1, D-054)
│   │   │   └── swing.py              #   arm_swing: overhand swings, peak wrist speed and hand reach in metres (ADR-0002 S2)
│   │   ├── evaluation/               # numpy-only metrics shared by benchmarks, data engine, training (D-039)
│   │   │   ├── keypoints.py          #   OKS, COCO greedy matching, AP@[.50:.95], PCK
│   │   │   ├── compare.py            #   agreement of a candidate run with a reference run
│   │   │   └── coco.py               #   COCO keypoints ground truth; AP / PCK of keypoint records
│   │   └── pipeline/
│   │       ├── packet.py             #   internal Packet (never leaves the pipeline)
│   │       ├── queue.py              #   BoundedQueue + backpressure policies
│   │       └── runner.py             #   assembly checks, stage threads, fallback, shutdown, RunSummary
│   ├── adapters/                # model runtimes, files, video, telemetry
│   │   ├── runtime/                  # inference backends (tensors in → tensors out)
│   │   │   ├── fake.py               #   deterministic FakeBackend + FaultPlan (CI, failure injection)
│   │   │   ├── model_store.py        #   models://<name> resolution, hash verification, fetch
│   │   │   ├── manifests/            #   built-in model manifests (JSON), incl. derived *-fp16
│   │   │   ├── onnx_transforms.py    #   derived-model transforms (fp16); the only onnx / converter import
│   │   │   ├── onnxruntime_backend.py#   CPU / CUDA (TensorRT EP in M6); verifies active providers (R1)
│   │   │   └── tensorrt_backend.py   #   (M6) native TRT + engine cache
│   │   ├── io/                       #   data_paths.py: data://<path> → $VISIONARCH_DATA (DATA_POLICY §2)
│   │   │   ├── sources/              #   video_file.py (OpenCV; offline or real-time playback), coco_images.py, synthetic.py; camera / RTSP later
│   │   │   └── sinks/                #   jsonl.py (+ read_records), video.py (overlay / skeleton-only rendering)
│   │   └── telemetry/                # Metrics implementations
│   │       └── memory.py             #   InMemoryMetrics (tests, short runs); file / exporters later
│   └── shared/                  # used by every layer above
│       ├── core/                     # ★ contract layer — no dependency except numpy
│       │   ├── types.py              #   Timestamp, TensorSpec, Device, Precision
│       │   ├── observation.py        #   Observation, modalities, ObservationSpec
│       │   ├── results.py            #   Result base, standard kinds, ActionSpace, Prediction
│       │   ├── skeletons.py          #   keypoint skeletons (coco17)
│       │   ├── artifact.py           #   ModelManifest / ModelFile (model-artifact contract, P6)
│       │   ├── backend.py            #   InferenceBackend contract, BACKENDS
│       │   ├── model.py              #   TaskModel, pre/post-processor, ImageTransform, TASK_MODELS
│       │   ├── io.py                 #   ObservationSource, ResultSink, ResultRecord, SOURCES / SINKS
│       │   ├── guard.py              #   Guardrail, ActionShield, FallbackPolicy, Verdict, registries
│       │   ├── analysis.py           #   Analyzer, AnalysisInput, ANALYZERS, chain checks (ADR-0002)
│       │   ├── metrics.py            #   Metrics contract + no-op default
│       │   ├── errors.py             #   error taxonomy
│       │   └── registry.py           #   name → implementation registration / lookup
│       └── ops/                      # pure numpy operations shared by tasks and guardrails (D-034)
│           ├── boxes.py              #   areas, IoU matrix, class-aware NMS, clipping
│           ├── image.py              #   nearest / bilinear resize (OpenCV INTER_LINEAR semantics)
│           ├── geometry.py           #   camera from court references with tolerances, gravity scale, flight-time height (ADR-0002 §2.4)
│           └── kinematics.py         #   2D centre of mass from COCO17 segment masses (ADR-0002 §2.4)
├── configs/                      # example pipelines: demo_synthetic / demo_pose_synthetic (no files needed), video_yolox, video_pose, ...
├── projects/                     # projects built on the framework (VISION.md "Framework and projects")
│   └── volleyball_pose/
│       ├── configs/              #   pipeline / training / benchmark configs
│       ├── data/manifests/       #   data manifests only (DATA_POLICY.md)
│       ├── docs/                 #   project-specific docs (data collection, results)
│       └── reports/              #   evaluation and benchmark reports
├── packages/                     # workspace packages outside the inference stack (ADR-0001, D-042)
│   ├── visionarch-data/          #   data engine: contracts/, manifest_io, media, ingest, pseudo_label, review_select, curate, export, labeller (event / court-point labelling page), calibrate (camera from court points); annotation_io (planned)
│   └── visionarch-train/         #   training: lift_data / lift_model / lift_train (shared 3D encoder, D-055); recipe, trainer, export_model, evaluate (planned)
├── contracts/                    # module contracts (Phase R2) and shared conventions
├── STATE/                        # refactoring milestones, handoff, legacy inventory
├── .agents/                      # role procedures: coder, reviewer, orchestrator
├── tests/                        # layout and suites: ENGINEERING.md §3
│   ├── contracts/                # ★ shared contract suites
│   ├── unit/
│   ├── architecture/             # architecture gates, frozen baseline, core allowlist
│   ├── integration/              # CLI and pipeline with real adapters
│   └── system/                   # sil/: assembled demos; hil/: GPU and fetched models
├── docker/                       # training image (D-018), later inference images
└── .github/                      # CI workflow, PR template (Definition of Done), issue template
```

---

## 5. Core Interfaces

> Implemented in `src/visionarch/shared/core/` (D-028). The code is authoritative for exact signatures; this section owns
> the intent and the invariants. All core types are immutable; numpy arrays inside them are made **read-only** at
> construction, so stages running in different threads share them without copying (DP-1).

**Conventions** (apply to every contract and implementation):
- **Coordinates**: every public box and keypoint is in *absolute pixels of the original frame* of its stream; boxes are
  `x1, y1, x2, y2` float32. Undoing resize, letterbox, and crop is the post-processor's job (`ImageTransform`).
- **Images**: `uint8`, `H x W x 3`, **BGR** unless the `Image.color` field says otherwise.
- **Time**: integer nanoseconds on a named clock (`Timestamp`); durations in seconds as floats.
- **Scores**: probabilities in `[0, 1]`. Unknown keypoints are marked by `valid = False`, never by NaN — NaN always
  means a numeric failure (FM-RT-01).
- **Names**: stream, output, rule, and registry names are stable identifiers; metric names are dotted (§5.8).

### 5.1 Time and basic types (`core/types.py`)

```python
@dataclass(frozen=True)
class Timestamp:                     # P3: every time value names its clock
    t_ns: int                        # nanoseconds in that clock
    clock: str                       # e.g. "cam0", "sim", "system"

class Device(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"                    # Jetson is CUDA too (unified memory exposed as a capability)

class Precision(str, Enum):
    FP32 = "fp32"; FP16 = "fp16"; INT8 = "int8"

@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]           # -1 = dynamic axis
    dtype: np.dtype

TensorLike = np.ndarray              # Phase 2: DLPack-compatible device buffers (capability-gated)
```

### 5.2 Observation — the input contract (`core/observation.py`, P1)

```python
class Modality:                      # base of every stream payload
    t: Timestamp

@dataclass(frozen=True)
class Image(Modality):
    pixels: np.ndarray               # H×W×3 uint8 (or H×W for gray), read-only
    color: Literal["bgr", "rgb", "gray"]
    t: Timestamp
    intrinsics: CameraIntrinsics | None = None   # needed for 3D later

@dataclass(frozen=True)
class Text(Modality):                # instructions / prompts
    text: str
    t: Timestamp

# planned: Depth, PointCloud, JointState (proprioception)

@dataclass(frozen=True)
class Observation:
    obs_id: int                      # strictly increasing within a source
    source_id: str
    t: Timestamp                     # reference time of the bundle
    streams: Mapping[str, Modality]  # e.g. {"cam0": Image(...)}; robotics adds "cam1", "joints", "instruction"
    meta: Mapping[str, Any] = {}

    def image(self, name: str) -> Image: ...     # typed accessor; raises ContractViolation if missing / wrong type

@dataclass(frozen=True)
class StreamSpec:
    name: str
    modality: type[Modality]
    required: bool = True

@dataclass(frozen=True)
class ObservationSpec:               # what a model needs; checked against the source at assembly time (fail fast)
    streams: tuple[StreamSpec, ...]
    def validate(self, obs: Observation) -> None: ...                    # ContractViolation
    def check_provided(self, provided: Mapping[str, type[Modality]]) -> None: ...   # ConfigError
```

A single video is the simplest observation: one `Image` stream. Prompts and instructions are `Text` streams, so
no separate "request" argument is needed anywhere in the model API.

### 5.3 Results — open, registered kinds (`core/results.py`)

```python
class Result(ABC):
    kind: ClassVar[str]              # registry key, e.g. "detections"
    schema_version: ClassVar[int]    # bumped when the serialized form changes
    # invariants are enforced in the constructor: an invalid result cannot exist (ContractViolation)
    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...                 # JSON-serializable, includes kind + version
    @classmethod
    @abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self: ...

RESULT_KINDS: Registry[type[Result]]     # standard kinds are registered by core; projects register their own
def register_result_kind(cls): ...       # class decorator for project-defined kinds
def result_from_dict(data) -> Result: ...  # dispatches on data["kind"]

Prediction = Mapping[str, Result]        # named outputs of one model for one observation
```

**Contract vs plausibility.** Constructors enforce *structural* invariants only (shapes, dtypes, finiteness,
value ranges). Whether a structurally valid result is *plausible* — an inverted or out-of-frame box, an impossible
pose, an action outside its space — is a guardrail / shield decision with a `Verdict`, never an exception:
models are allowed to be wrong, implementations are not.

Standard kinds (struct-of-arrays: one numpy array per field, so post-processing and guardrails stay vectorized):

| kind (class) | Fields | Structural invariants (constructor) |
|------|--------|------------------------------------|
| `detections` (`DetectionsResult`) | `stream`, `boxes (N,4)` xyxy, `scores (N,)`, `class_ids (N,)`, `labels: Mapping[int, str]` | float32 finite boxes in original-frame pixels, scores in [0, 1], consistent N |
| `keypoints` (`KeypointsResult`) | `stream`, `skeleton`, `boxes (N,4)`, `box_scores (N,)`, `points (N,K,2)`, `point_scores (N,K)`, `valid (N,K)` bool | K matches the registered skeleton; finite points (unknown points are marked by `valid`, never by NaN); scores in [0, 1] |
| `regression` (`RegressionResult`) | `values: Mapping[str, ndarray]`, `units: Mapping[str, str]` | at least one value; finite; every value has a unit |
| `text` (`TextResult`) | `text`, `finish_reason`, `structured: Mapping \| None` | `finish_reason` in {stop, length, timeout, error} |
| `action` (`ActionResult`) | `space: str`, `values (H,D)`, `t: Timestamp`, `dt: float` | H ≥ 1, D ≥ 1, finite values, dt > 0 (D vs. the `ActionSpace` is checked by the shield) |
| `tracks` (`TracksResult`) | `source_output`, `track_ids (N,)` int64, `hits (N,)`, `confirmed (N,)` bool | aligned with the N items of `source_output` (checked by the tracker); ids ≥ −1 (−1 = untracked), unique per frame; an untracked item is never confirmed |
| `events` (`EventsResult`) | `events: tuple[Event]`; `Event`: `event_type`, `track_id`, `t_start`, `t_end`, `values`, `units`, `uncertainty` | end not before start, same clock; every value has a unit; finite values; uncertainty ≥ 0 and only for existing values |
| `segmentation` | planned | — |

Skeletons (keypoint names, bones, left/right pairs) are registered in `SKELETONS` (`core/skeletons.py`);
`coco17` ships with the framework. Pose guardrails read bones and left/right pairs from the skeleton.

```python
@dataclass(frozen=True)
class ActionSpace:                   # P2: declared by the robot / simulator config
    name: str                        # e.g. "joint_position", "ee_delta"
    dim: int
    low: np.ndarray; high: np.ndarray        # per-dimension limits
    max_rate: np.ndarray | None              # per-second limits
    units: tuple[str, ...]
```

Every registered kind — standard or project-defined — must pass the shared result contract suite
(valid instances construct and round-trip through `to_dict` → `from_dict`; each broken invariant raises
`ContractViolation`). The suite fails if a registered kind has no contract cases.

### 5.4 Inference backend — the runtime boundary (`core/backend.py`)

```python
@dataclass(frozen=True)
class BackendCapabilities:
    devices: frozenset[Device]
    precisions: frozenset[Precision]
    dynamic_shapes: bool
    supports_device_buffers: bool    # IOBinding / zero-copy (Phase 2)

@dataclass(frozen=True)
class BackendConfig:
    model_uri: str                   # P5: local path or remote URI, resolved through the model manifest
    device: Device
    precision: Precision
    device_index: int = 0
    options: Mapping[str, Any] = {}  # backend-specific options, isolated

class InferenceBackend(Protocol):
    """Tensors in → tensors out. Knows nothing about tasks or model semantics.
    Constructed with no arguments besides `metrics`; model, device, precision, and options arrive via `load`,
    so the assembler can build any backend from config (§3.1). Specs are read from the model at `load`."""
    capabilities: BackendCapabilities
    def load(self, config: BackendConfig) -> None: ...      # verifies the device actually in use (no silent fallback)
    @property
    def input_specs(self) -> Sequence[TensorSpec]: ...
    @property
    def output_specs(self) -> Sequence[TensorSpec]: ...
    def infer(self, inputs: Mapping[str, TensorLike]) -> dict[str, TensorLike]: ...
    def warmup(self, iterations: int = 3) -> None: ...
    def close(self) -> None: ...
```

### 5.5 Task model — the model boundary (`core/model.py`)

```python
@dataclass(frozen=True)
class ImageTransform:                # pre-processing geometry, carried to post-processing
    scale_x: float; scale_y: float   # resize factors
    pad_x: float; pad_y: float       # letterbox padding
    crop_x0: float; crop_y0: float   # crop origin in the original frame (top-down pose)
    def to_original(self, points: np.ndarray) -> np.ndarray: ...   # model pixels → original-frame pixels

PreprocessMeta = Mapping[str, ImageTransform]                         # per input stream

class Preprocessor(Protocol):
    def __call__(self, batch: Sequence[Observation]) -> tuple[dict[str, TensorLike], Sequence[PreprocessMeta]]: ...

class Postprocessor(Protocol):
    def __call__(self, outputs: Mapping[str, TensorLike], metas: Sequence[PreprocessMeta]) -> Sequence[Prediction]: ...

class TaskModel(Protocol):
    """The only 'model' abstraction the pipeline knows: a single forward pass, a composite (§5.11),
    or a generation loop (VLM / VLA) all look the same from outside."""
    model_id: str                            # traceability: name + version + precision
    input_spec: ObservationSpec              # streams it needs
    output_spec: Mapping[str, str]           # output name → result kind
    def predict(self, batch: Sequence[Observation]) -> Sequence[Prediction]: ...

@runtime_checkable
class VerdictSource(Protocol):               # optional: models that run guardrails internally (§5.11)
    def take_verdicts(self) -> Sequence[Sequence[Verdict]]: ...   # per observation of the last predict
```

The runner merges a `VerdictSource`'s verdicts into the observation's record, so decisions made inside a model are
as visible as pipeline-level ones (DP-4).

> 💡 **Why two levels of abstraction (backend vs task model)?** Detection is a single `pre → backend.infer → post` pass,
> but a VLM / VLA needs a generation loop, a KV cache, and text inputs, which a single `infer(tensor) -> tensor` cannot express.
> The backend is the runtime boundary and the task model is the model boundary, so YOLOX → RT-DETR (swap task model),
> ORT → TensorRT (swap backend), and detection → VLA (new task model, new result kinds) are independent changes.

### 5.6 I/O (`core/io.py`)

```python
@dataclass(frozen=True)
class SourceInfo:
    source_id: str
    streams: Mapping[str, type[Modality]]    # what this source provides — checked against ObservationSpec
    is_live: bool
    nominal_rate_hz: float | None
    length: int | None                       # number of observations, if known

class ObservationSource(Protocol):
    info: SourceInfo
    def open(self) -> None: ...
    def read(self) -> Observation | None: ...    # None = end of stream
    def close(self) -> None: ...

@dataclass(frozen=True)
class ResultRecord:                  # what sinks receive; the pipeline's internal packet never leaves the pipeline
    obs_id: int; source_id: str; t: Timestamp
    model_id: str
    predictions: Prediction          # after guardrails
    verdicts: tuple[Verdict, ...]
    timings_s: Mapping[str, float]
    observation: Observation | None  # for rendering sinks; never serialized (no source pixels in files)

class ResultSink(Protocol):
    def write(self, record: ResultRecord) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
```

Sinks depend only on `core`; they never see `pipeline` types (dependency direction, ER-2).

### 5.7 Guardrails, action shield, and fallback (`core/guard.py`)

```python
class VerdictLevel(str, Enum):
    PASS = "pass"; FLAGGED = "flagged"; REJECTED = "rejected"

@dataclass(frozen=True)
class Verdict:
    level: VerdictLevel
    rule_id: str
    output: str                      # which named output it judged
    reasons: tuple[str, ...]
    refined: Result | None           # set when the rule refined the result (e.g. removed low-confidence boxes)

@dataclass(frozen=True)
class GuardContext:
    observation: Observation         # sizes, timestamps, streams
    history: Sequence[HistoryEntry]  # earlier accepted predictions of the source, with obs_id and t (temporal rules)
    model_id: str

class Guardrail(Protocol):
    rule_id: str
    applies_to: frozenset[str]       # result kinds
    def check(self, output: str, result: Result, ctx: GuardContext) -> Verdict: ...

class ActionShield(Protocol):        # P2 — mandatory for every "action" output
    space: ActionSpace
    def enforce(self, action: Result, ctx: GuardContext) -> tuple[Result, Verdict]: ...   # clamp / rate-limit / reject

class FallbackPolicy(Protocol):
    def on_error(self, error: InferenceError, obs: Observation) -> FallbackAction: ...
    # FallbackAction: RETRY | SWITCH_BACKEND (cuda → cpu) | USE_LAST_GOOD | EMIT_EMPTY | ABORT
```

- A guard chain applies rules in order; refinements feed the next rule; the overall level is the worst level.
- **Structural safety guarantee**: `require_action_shields(output_spec, shields)` is called at assembly; a model
  that declares an `action` output without an `ActionShield` raises `ConfigError`. No configuration can disable it.
- A non-`PASS` verdict must state at least one reason (`ContractViolation` otherwise) — no silent decisions.

Framework guardrail rules (§5.7). Every rule exists because of at least one failure mode in [`FAILURE_MODES.md`](FAILURE_MODES.md);
domain-specific rules (e.g. a volleyball court region) live in projects and are registered through config.

| rule_id | Check | Effect | Milestone |
|---------|-------|--------|-----------|
| `confidence_floor` | drop detections with score < τ | refine | M1 (reference rule) |
| `geometry_sanity` | inverted / outside the frame / smaller than a minimum / abnormal aspect ratio / near-duplicate (same class, IoU > τ) → removed; partially outside → clipped | refine; FLAGGED when boxes are removed | M2 |
| `class_allowlist` | drop out-of-domain classes | refine (PASS) | M2 |
| `count_cap` | abnormally many detections (hallucination burst) | FLAGGED | M2 |
| `person_cap` | too many persons for top-down pose (latency bound, D-011) | refine (keep top-k) + FLAGGED | M2 |
| `numeric_sanity` | NaN / Inf in backend outputs (typical FP16 overflow); enforced at the model boundary by `ensure_finite` → `NumericalInstability` | fallback (verdict `fallback`) | M1 |
| `min_person_size` | person bbox too small for reliable keypoints; the person is kept | FLAGGED (low reliability) | M2 |
| `keypoint_confidence` | per-keypoint score < τ → keypoint marked *unknown*, never guessed | refine | M2 |
| `crop_overlap` | two person boxes overlap strongly (intersection over the smaller box) → keypoints may mix people | FLAGGED | M5 (built) |
| `bone_length_consistency` | a bone's length jumps between frames, or left and right bones differ beyond a generous ratio | FLAGGED | M5 (built) |
| `joint_angle_limits` | elbow / knee hyper-extension — **deferred**: needs 3D lifting; in 2D almost any angle is a valid projection (D-043) | FLAGGED | Later |
| `lr_swap_check` | left/right keypoints mirrored relative to the previous frame | refine (swap back) or FLAGGED | M5 (built) |
| `temporal_smoothness` | keypoint speed above a bound in body heights per second | FLAGGED, or refine (mark *unknown*) | M5 (built) |
| `flight_trajectory` | while airborne, the centre of mass does not follow a ballistic (constant-acceleration) path — needs take-off / landing detection; volleyball project rule (D-044) | FLAGGED | Later |

Temporal rules read `GuardContext.history` (accepted predictions with their timestamps, P3), associate people with
the previous frame by box IoU (no tracker yet, FM-PE-10), and normalize distances by box height (D-043).

### 5.8 Metrics — the telemetry contract (`core/metrics.py`)

```python
class Metrics(Protocol):
    def timing(self, name: str, seconds: float, **tags: str) -> None: ...
    def gauge(self, name: str, value: float, **tags: str) -> None: ...      # e.g. VRAM in use
    def count(self, name: str, n: int = 1, **tags: str) -> None: ...
    def span(self, name: str, **tags: str) -> ContextManager[None]: ...      # with metrics.span("detector"): ...

NULL_METRICS: Metrics                # no-op default — modules stay testable in isolation
```

- `core` owns only the contract; implementations (in-memory, file, Prometheus, ...) live in `telemetry/`.
- Components that report metrics take `metrics: Metrics = NULL_METRICS` as a keyword-only constructor argument;
  the pipeline injects the real implementation at assembly time **and** times every stage from outside.
- Names are dotted and stable (`stage.<stage>.latency_s`, `pipeline.latency_s` from hand-over by the source to
  the sink write, `backend.infer.latency_s`)
  because benchmark reports depend on them.

### 5.9 Registry (`core/registry.py`)

```python
class Registry(Generic[T]):
    def register(self, name: str) -> Callable[[T], T]: ...   # decorator; duplicate name → ConfigError
    def get(self, name: str) -> T: ...                        # unknown name → ConfigError listing known names
    def names(self) -> tuple[str, ...]: ...
```

One registry per component category, owned by the module that defines the contract: `BACKENDS` (`backend.py`),
`TASK_MODELS` (`model.py`), `SOURCES` / `SINKS` (`io.py`), `GUARDRAILS` / `ACTION_SHIELDS` / `FALLBACK_POLICIES`
(`guard.py`), `RESULT_KINDS` (`results.py`), `SKELETONS` (`skeletons.py`). Configs select components by these
names (D-017). Classes are registered with `REGISTRY.add(name, Cls)` after the class body, which keeps the class's own
type visible to type checkers.

### 5.10 Error taxonomy (`core/errors.py`)

```
VisionArchError
├── ConfigError                # startup validation failure (fail fast)
├── ContractViolation          # an implementation broke a contract (shape / dtype / range / missing stream)
├── SourceError                # decode failure, abnormal EOF
└── InferenceError
    ├── BackendUnavailable     # CUDA / driver / DLL load failure → CPU fallback candidate
    ├── InferenceTimeout
    └── NumericalInstability   # NaN / Inf
```

### 5.11 Model graph — composite task models (`tasks/pose/top_down.py`, D-011, D-035)
Top-down pose chains two models: `detector → guarded persons → crops → pose`.

```
 Observation ──▶ detector.predict ──▶ detections ─────────────────────────────▶ output "detections" (unchanged)
                                         │ persons (class == person_class)
                                         ▼
                                  person_guards (geometry_sanity, min_person_size, person_cap, …)
                                         │ verdicts → VerdictSource → record
                                         ▼
                                  crop_transform per person (padding 1.25, model aspect ratio)
                                         │ affine_crop (OpenCV warpAffine semantics), RGB + ImageNet normalization
                                         ▼
                                  pose backend: one batched call (or one call per crop for static-batch models)
                                         │ SimCC decoding → ImageTransform.to_original
                                         ▼
                                  output "pose" (keypoints, original-frame pixels)
```

- **Invisible to the pipeline**: `TopDownPose` is an ordinary `TaskModel` with two named outputs, so the runner, guard
  chain, and sinks need no changes, and the detector is any task model with a `detections` output (DP-5).
- **Guardrails between models**: person guards run before any crop is made — bounding latency (`person_cap`, R8) and
  keeping implausible boxes away from the pose model. Their verdicts reach the record through `VerdictSource` with
  output name `persons` (DP-4).
- **Geometry**: each crop's `ImageTransform` (scale + crop origin) is the exact inverse of the sampling, so keypoints
  return to original-frame pixels; a round-trip test pins it.
- **Failure semantics**: an inference error in either sub-model fails the whole prediction, and the fallback policy
  decides (§3). Partial results (detections without pose) are a later refinement.
- **Configuration**: the composite's `detector` (typed `TaskModel`) and `person_guards` (typed `list[Guardrail]`) are
  nested config sections built recursively by the assembler (§3.1); errors name their full path.
- **Verification status**: decoding and geometry are tested against crafted outputs; the real `rtmpose-m` export is
  verified on the reference laptop (its download host is blocked in the agent sandbox).

### 5.12 Model artifacts (`core/artifact.py`, `runtime/model_store.py`, P5 / P6)
```python
@dataclass(frozen=True)
class ModelFile:      path: str; url: str; sha256: str | None; archive_member: str | None
@dataclass(frozen=True)
class ModelManifest:  # schema_version 1
    name: str; version: str; task: str; entry: str; files: tuple[ModelFile, ...]
    license: str; license_notes: str; source: str; preprocessing: Mapping[str, Any]
```
- A manifest is the **only** thing training and inference share: training produces one (M4), inference consumes it.
- Built-in manifests ship in `runtime/manifests/*.json`; `VISIONARCH_MANIFESTS` adds directories (projects, trained models).
- `model_uri: models://<name>` resolves to the store (`VISIONARCH_MODELS`, default `~/.cache/visionarch/models`).
  Every load verifies the SHA-256 of every file (DP-9); a missing or altered file fails at assembly with the command
  to fix it. Unpinned hashes are recorded at first fetch (trust on first use) and must then be pinned in the manifest.
- **Derived models** (D-038): a file whose `url` is `derive://<transform>/<model>` is built locally from that model's
  entry file when fetched (e.g. `yolox-s-fp16`). Its hash is recorded, never pinned, because the output depends on
  the converter version. FP16 exports take float16 inputs and outputs. Task models cast their tensors to the declared
  input dtype, decode in float32, and tag `model_id` with the precision (`yolox-640x640-fp16`).
- Weights' license and training-data terms live in `license` / `license_notes` (`DATA_POLICY.md`).

---

### 5.13 Analysis — reasoning across frames (`core/analysis.py`, ADR-0002)

```python
@dataclass(frozen=True)
class AnalysisInput:
    observation: Observation
    predictions: Mapping[str, Result]   # accepted model outputs + outputs of earlier analyzers
    final: bool                         # last observation of the stream: close open phases

class Analyzer(Protocol):
    analyzer_id: str
    inputs: Mapping[str, str]           # named output → kind it reads
    outputs: Mapping[str, str]          # named output → kind it returns on every update
    def update(self, item: AnalysisInput) -> Mapping[str, Result]: ...

ANALYZERS: Registry[type[Analyzer]]
def check_analyzer_chain(model_outputs, analyzers) -> dict[str, str]   # assembly (DP-2)
```

- **Chain**: analyzers run in config order; each sees the model's accepted outputs and every earlier analyzer's
  outputs. Assembly fails when an input is missing or of another kind, or an output name is taken.
- **Every update returns exactly the declared outputs** (an empty `events` result when nothing completed);
  anything else is a `ContractViolation`.
- **One source, in order**: an analyzer's state belongs to one source; a second source id in the same run is a
  `ContractViolation` (multi-source analysis comes with multi-camera observations).
- **Late emission** (P3): an event is emitted with the observation at which it becomes known and carries the times
  it describes (`t_start`, `t_end`).
- **Determinism**: the same input sequence gives the same outputs (replayable from JSON lines).
- Analysis guardrails (plausibility of derived values) use the `Guardrail` contract on analyzer outputs — with S1.

| analyzer | Reads → produces | Notes |
|----------|------------------|-------|
| `iou_tracker` | `keypoints` or `detections` → `tracks` | Constant-velocity box prediction over timestamps, greedy IoU matching, `min_hits` to confirm, `max_age_s` to drop, only boxes ≥ `new_track_score` start a track. Identity swaps of crossing players with similar boxes are possible (FM-PE-10) |
| `flight_phases` | `keypoints` (COCO17) + `tracks` → `events` (`flight`) | Per confirmed track: ground row = median lower-ankle row of the recent grounded past; a rise above `takeoff_rise` × box height confirms a flight, the crossing of `contact_rise` times take-off; landing is the first frame whose downward foot speed drops below `landing_stop_ratio` of the fastest descent (independent of the take-off row, so jumps that move in depth still land). Values: with a calibrated `camera` (or `camera_file`, written by `visionarch-data calibrate`), the CoM apex, wrist peak, and hand peak above the floor in world metres (D-054; apex ray met with the vertical line above the floor position interpolated between the planted feet, `Camera.on_vertical`); the same from the gravity scale alone (`*_gravity_m`); auxiliary flight time and `g T² / 8` (with ±1-frame uncertainty), gravity scale from a parabola fit of the CoM (`ops/kinematics.py`), CoM and foot rise in px and gravity metres, fit residual, optional scale vs. a stature prior. Rejects short, overlong, and non-ballistic flights |
| `arm_swing` | `keypoints` (COCO17) + `tracks` → `events` (`swing`) | Needs a calibrated `camera` / `camera_file`. Per confirmed track and arm: floor position = median ankle midpoint back-projected at `ankle_height_m`; shoulder, elbow, wrist placed on the vertical plane through it facing the camera (`Camera.on_facing_plane`); wrist speed over at least `speed_span_s`. A swing is a stretch faster than `min_speed_mps` with the wrist above the shoulder at some point. Values: peak wrist speed (F4) and its time, highest hand (wrist + `hand_extension` forearm) and wrist above the floor while fast (F3 proxy until the ball times the contact). One view loses motion along the line of sight |

## 6. Testing
Owned by [`ENGINEERING.md` §3](ENGINEERING.md#3-testing): test kinds, the contract suites, coverage gates, and
failure injection with `FakeBackend`.

---

## 7. Risks & Early Warnings
Design and engineering risks. Runtime AI failures and their defenses are catalogued in [`FAILURE_MODES.md`](FAILURE_MODES.md).

| # | Risk | Mitigation |
|---|------|------------|
| R1 | On Windows, onnxruntime-gpu CUDA/cuDNN DLL mismatch silently falls back to CPU | Verify the active EP after load; raise `BackendUnavailable` if it differs from the requested device (no silent fallback) |
| R2 | TensorRT engines depend on GPU architecture and TRT version → not portable | Engine cache key = (model hash, GPU SM, TRT version, precision) |
| R3 | NaN / accuracy loss in FP16 | `numeric_sanity` guard + accuracy regression vs FP32 (benchmark harness) |
| R4 | File decoding outruns inference → unbounded queues, memory growth | Bounded queues + BLOCK policy, queue-depth telemetry |
| R5 | Per-frame numpy allocations waste GC time and memory bandwidth | Phase 1: reusable preprocess output buffers / Phase 2: pinned memory + IOBinding |
| R6 | Model licensing (Ultralytics is AGPL-3.0) | Apache-2.0 reference models only (D-005) |
| R7 | VLM latency (hundreds of ms to seconds) does not fit a frame-synchronous pipeline | Separate asynchronous VLM branch (keyframe sampling) that never blocks the main loop |
| R8 | Top-down pose latency grows with person count | `person_cap` guardrail + batched crops (§5.11) |
