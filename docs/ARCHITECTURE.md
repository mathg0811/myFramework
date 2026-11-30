# Architecture & Interface Design

> Owner of: extensibility principles, layers, data flow, folder structure, interfaces, risks.
> Status: **ACCEPTED (baseline)**. Changes go through PRs with a doc diff. Decisions referenced as D-xxx are in [`DECISIONS.md`](DECISIONS.md);
> what is built in which milestone is in [`ROADMAP.md`](ROADMAP.md).
>
> Pending revision: §5.11 (model graph) is designed in #8.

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
                 ┌───────────────────────────────────────────────┐
  apps / CLI     │  apps/  (run_video.py, bench.py)              │
                 └───────────────────────┬───────────────────────┘
                                         │ uses
                 ┌───────────────────────▼───────────────────────┐
  orchestration  │  pipeline/  Stage, BoundedQueue, Runner       │
                 └──┬──────────┬──────────────┬───────────┬──────┘
                    │          │              │           │
         ┌──────────▼──┐ ┌─────▼──────┐ ┌─────▼─────┐ ┌───▼────────┐
  modules│  io/        │ │  tasks/    │ │guardrails/│ │ telemetry/ │
         │ Source/Sink │ │ TaskModel  │ │ Guard,    │ │ Metrics    │
         │             │ │ Pre / Post │ │ Fallback  │ │ impls      │
         └──────┬──────┘ └─────┬──────┘ └─────┬─────┘ └───┬────────┘
                │        ┌─────▼──────┐       │           │
                │        │  runtime/  │       │           │
                │        │ Backend    │       │           │
                │        │ (ORT/TRT/  │       │           │
                │        │  Fake)     │       │           │
                │        └─────┬──────┘       │           │
                └──────────────┴──────┬───────┴───────────┘
                               ┌──────▼──────┐
  contracts                    │   core/     │  types, Protocols, Metrics contract, errors, registry
                               │ (numpy only)│  ← no third-party dependencies
                               └─────────────┘
```

**Rule**: no imports against the arrows; siblings do not import each other. `tasks/` knows only the backend *Protocol*, never a concrete backend (onnxruntime, ...). Cross-cutting services (metrics) are contracts in `core` with implementations injected by the pipeline. Concrete implementations are selected through the `registry` and config.

---

## 3. Data Flow (Runtime View)

```
 ObservationSource ──Q1──▶ Preprocess ──Q2──▶ Infer ──Q3──▶ Postprocess ──Q4──▶ Guardrails ──Q5──▶ Sink
  (decode thread)          (letterbox,        (Backend      (decode, NMS,        (verdicts,         (json / video /
                            normalize)         .infer)       inverse xform)       action shield,     metrics)
                                                                                  fallback)

  Inside the pipeline a Packet travels through every queue and is filled in progressively:
  { observation, preprocess_meta, raw_outputs, predictions, verdicts, timings }
  Sinks receive a ResultRecord (core type), never the internal Packet.
```

- Q1–Q5: `BoundedQueue(maxsize, policy)` — policies: `BLOCK` (default; deterministic for file input) / `DROP_OLDEST` (live) / `DROP_NEWEST`
- Shutdown: source EOF → `EndOfStream` sentinel propagates → stages stop in order (graceful shutdown)
- Errors: a stage exception is wrapped per packet as `PacketError` and forwarded downstream (no whole-pipeline crash); only fatal errors stop the Runner
- Metrics: the runner injects one `Metrics` implementation into every component and times each stage itself (§5.8)

> ⚠️ **Design warning 1 — lost preprocessing metadata**: if letterbox scale/pad does not reach the Postprocessor, bbox coordinates are wrong (the most common bug of this kind). `PreprocessMeta` (an `ImageTransform` per stream) is therefore a mandatory packet field, and a contract test verifies the round trip.
>
> ⚠️ **Design warning 2 — the GIL**: Phase 1 is thread-based. onnxruntime `run()` and OpenCV decode/resize release the GIL, so threads suffice. Python-level NMS/post-processing loops hold the GIL and must be vectorized with numpy. Windows has no `fork`, making multiprocessing expensive; process separation is a Phase 2 topic.

---

## 4. Folder Structure

```
myFramework/
├── AGENTS.md                     # agent entry point (CLAUDE.md imports it)
├── README.md / README.ko.md
├── pyproject.toml                # src layout, extras: [cpu], [gpu], [dev]
├── docs/
│   ├── *.md                      # VISION, ROADMAP, DECISIONS, ARCHITECTURE, ... (see AGENTS.md)
│   ├── adr/                      # Architecture Decision Records
│   └── troubleshooting/          # incident / fix history
├── src/visionarch/
│   ├── core/                     # ★ contract layer — no dependency except numpy
│   │   ├── types.py              #   Timestamp, TensorSpec, Device, Precision
│   │   ├── observation.py        #   Observation, modalities, ObservationSpec
│   │   ├── results.py            #   Result base, standard kinds, ActionSpace, Prediction
│   │   ├── skeletons.py          #   keypoint skeletons (coco17)
│   │   ├── backend.py            #   InferenceBackend contract, BACKENDS
│   │   ├── model.py              #   TaskModel, pre/post-processor, ImageTransform, TASK_MODELS
│   │   ├── io.py                 #   ObservationSource, ResultSink, ResultRecord, SOURCES / SINKS
│   │   ├── guard.py              #   Guardrail, ActionShield, FallbackPolicy, Verdict, registries
│   │   ├── metrics.py            #   Metrics contract + no-op default
│   │   ├── errors.py             #   error taxonomy
│   │   └── registry.py           #   name → implementation registration / lookup
│   ├── runtime/                  # inference backends (tensors in → tensors out)
│   │   ├── fake.py               #   deterministic FakeBackend (CI)
│   │   ├── onnxruntime_backend.py#   CPU / CUDA / TensorRT EP
│   │   └── tensorrt_backend.py   #   (Step 3) native TRT + engine cache
│   ├── tasks/                    # per-task pre/post-processing + TaskModel assembly
│   │   ├── common/               #   letterbox, normalize, nms (numpy)
│   │   ├── detection/            #   YOLOX / RT-DETR adapters
│   │   ├── pose/                 #   RTMPose adapter (top-down)
│   │   ├── segmentation/         #   (planned)
│   │   └── vlm/                  #   (planned) includes generation loop
│   ├── io/
│   │   ├── sources/              #   video_file.py, image_dir.py
│   │   └── sinks/                #   json_sink.py, video_overlay_sink.py
│   ├── guardrails/
│   │   ├── rules/                #   confidence, geometry, class_allowlist, ...
│   │   ├── chain.py              #   run guard chain & merge verdicts
│   │   └── fallback.py           #   policy on backend failure
│   ├── pipeline/
│   │   ├── packet.py             #   internal Packet (never leaves the pipeline)
│   │   ├── queue.py              #   BoundedQueue + backpressure policies
│   │   ├── stage.py              #   Stage base (thread worker)
│   │   └── runner.py             #   assembly / start / shutdown
│   ├── telemetry/                #   Metrics implementations: in-memory, file, exporters
│   └── config/                   #   pydantic schemas + YAML loader
├── configs/                      # framework-level example presets (det_cpu.yaml, det_cuda_fp16.yaml)
├── projects/                     # projects built on the framework (VISION.md "Framework and projects")
│   └── volleyball_pose/
│       ├── configs/              #   pipeline / training / benchmark configs
│       ├── data/manifests/       #   data manifests only (DATA_POLICY.md)
│       ├── docs/                 #   project-specific docs (data collection, results)
│       └── reports/              #   evaluation and benchmark reports
├── training/                     # training toolkit (separate package; inference never imports it — P6)
├── tests/
│   ├── contract/                 # ★ shared Protocol contract suites
│   ├── unit/
│   ├── integration/              # pipeline E2E with FakeBackend
│   └── fixtures/                 # short test videos, golden results
├── benchmarks/                   # latency / throughput scripts + recorded results
├── tools/                        # model export, ONNX validation, engine build
├── docker/                       # training image (D-018), later inference images
└── .github/workflows/            # CI: Linux + Windows × CPU; GPU on self-hosted
```

---

## 5. Core Interfaces

> Contract definitions (signatures), implemented in `src/visionarch/core/` (#4). Design accepted in D-028.
> The code is authoritative for exact signatures; this section owns the intent and the invariants.
> All core types are immutable; numpy arrays inside them are made **read-only** at construction, so stages running
> in different threads can share them without copying and without one stage mutating another's data.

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
    """Tensors in → tensors out. Knows nothing about tasks or model semantics."""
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
```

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

class ResultSink(Protocol):
    def write(self, record: ResultRecord) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...
```

Sinks depend only on `core`; they never see `pipeline` types (dependency direction, Engineering rule 2).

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
    history: Sequence[Prediction]    # previous predictions of the same source (temporal rules)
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
| `confidence_floor` | drop detections with score < τ | refine | M2 |
| `geometry_sanity` | bbox outside frame / inverted (x2 < x1) / zero area / abnormal aspect ratio / near-duplicate boxes (IoU > τ) | refine + FLAGGED | M2 |
| `class_allowlist` | drop out-of-domain classes | refine | M2 |
| `count_cap` | abnormally many detections (hallucination burst) | FLAGGED | M2 |
| `person_cap` | too many persons for top-down pose (latency bound, D-011) | refine (keep top-k) + FLAGGED | M2 |
| `numeric_sanity` | NaN / Inf in outputs (typical FP16 overflow symptom) | REJECTED → fallback | M2 |
| `min_person_size` | person bbox too small for reliable keypoints | FLAGGED (low reliability) | M2 |
| `keypoint_confidence` | per-keypoint score < τ → keypoint marked *unknown*, never guessed | refine | M2 |
| `crop_overlap` | two person boxes overlap strongly → keypoints may mix people | FLAGGED | M5 |
| `bone_length_consistency` | limb-length ratios outside anthropometric bounds, or a person's limb length jumps between frames | FLAGGED / refine | M5 |
| `joint_angle_limits` | elbow / knee hyper-extension, impossible joint configurations | FLAGGED | M5 |
| `lr_swap_check` | left/right keypoints mirrored relative to the previous frame | refine (swap back) + FLAGGED | M5 |
| `temporal_smoothness` | keypoint jumps exceeding plausible velocity / acceleration | refine (filter) + FLAGGED | M5 |
| `flight_trajectory` | while airborne, the centre of mass does not follow a ballistic (constant-acceleration) path | FLAGGED | M5 |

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
- Names are dotted and stable (`stage.infer.latency_s`, `backend.vram_bytes`) because benchmark reports depend on them.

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

### 5.11 Model graph (open — D-011, tracked in #8)
Top-down pose chains two models: `detector → crop persons → pose`. Draft direction, to be finalized in its own PR:
- A `CompositeTaskModel` implements the same `TaskModel` Protocol, so the pipeline stays unaware of chaining.
- Crop geometry is carried as `ImageTransform` (`crop_x0`, `crop_y0`), so keypoints map back to original-frame pixels.
- Intermediate results (person boxes) pass through guardrails (`confidence_floor`, `person_cap`) *before* the second model runs.
- Crops are batched into a single pose call to bound per-frame latency.

---

## 6. Test Strategy — Contract First

- `tests/contract/test_backend_contract.py`: a shared suite parametrized over every `InferenceBackend`
  (spec consistency, dtype preservation, repeat-call determinism, error after `close`, harmless warmup)
- `tests/contract/test_result_contract.py`: parametrized over every registered result kind
  (valid instances pass, each broken invariant raises `ContractViolation`, `to_dict` → `from_dict` round trip)
- `tests/contract/test_observation_contract.py`: read-only arrays, spec validation, typed accessors
- `tests/contract/test_preprocess_roundtrip.py`: letterbox → inverse round-trip error < 0.5 px
- `tests/integration/`: pipeline E2E with `FakeBackend` and a short fixture video; verifies `obs_id` order and count
- CI matrix: `{ubuntu, windows} × {py3.11}`, CPU only. GPU contract tests via `-m gpu` on the self-hosted runner (D-008)

---

## 7. Risks & Early Warnings
Design and engineering risks. Runtime AI failures and their defenses are catalogued in [`FAILURE_MODES.md`](FAILURE_MODES.md).

| # | Risk | Mitigation |
|---|------|------------|
| R1 | On Windows, onnxruntime-gpu CUDA/cuDNN DLL mismatch silently falls back to CPU | Verify the active EP after load; raise `BackendUnavailable` if it differs from the requested device (no silent fallback) |
| R2 | TensorRT engines depend on GPU architecture and TRT version → not portable | Engine cache key = (model hash, GPU SM, TRT version, precision) |
| R3 | NaN / accuracy loss in FP16 | `numeric_sanity` guard + accuracy regression vs FP32 (benchmarks/) |
| R4 | File decoding outruns inference → unbounded queues, memory growth | Bounded queues + BLOCK policy, queue-depth telemetry |
| R5 | Per-frame numpy allocations waste GC time and memory bandwidth | Phase 1: reusable preprocess output buffers / Phase 2: pinned memory + IOBinding |
| R6 | Model licensing (Ultralytics is AGPL-3.0) | Apache-2.0 reference models only (D-005) |
| R7 | VLM latency (hundreds of ms to seconds) does not fit a frame-synchronous pipeline | Separate asynchronous VLM branch (keyframe sampling) that never blocks the main loop |
| R8 | Top-down pose latency grows with person count | `person_cap` guardrail + batched crops (§5.11) |
