# Architecture

> Owner of: principles P1–P6, layers and dependency direction, the two flows and who runs them, module map, folder
> structure, project spaces, configuration and assembly, design risks.
> Not here: exact signatures, types, units, and errors → contracts; design principles for code (`DP-n`) and testing →
> [`ENGINEERING.md`](ENGINEERING.md); what is built when → [`ROADMAP.md`](ROADMAP.md); why it was decided →
> [`DECISIONS.md`](DECISIONS.md) and `adr/`; runtime AI failures → [`FAILURE_MODES.md`](FAILURE_MODES.md).
>
> Status: **provisional** (D-064) until the developer merges it. Implemented by the eight modules with a contract, the
> single files in `adapters/`, and `apps/main.py` with the folders it calls (command `visionarch-next`).
> The earlier structure still stands beside it, unchanged, behind the command `visionarch`: `apps/{cli,build,config,bench}`,
> `modules/{tasks,guardrails,analysis,pipeline}`, three files in `modules/evaluation`, `adapters/{runtime,io,telemetry}`,
> `shared/{core,ops}`, and `packages/`. The new code uses only `shared/ops` of it. Its removal is the developer's decision.
> Its comments that cite `§5.x` mean this file at commit `733f210`.

---

## 1. Extensibility Principles
The framework is the top-level structure of a system of applications: small code of its own, fixed contracts, and
replaceable parts below them.

| # | Principle | Meaning |
|---|-----------|---------|
| P1 | **Observation, not frame** | Inputs are timestamped bundles of streams: cameras, depth, point clouds, joint states, text. One image is the simplest case |
| P2 | **Outputs may be actions** | A model proposes, the system disposes: every action passes the safety shield before a device sees it |
| P3 | **Time is first-class** | Every value carries a time and its clock; steps have time limits and deadlines |
| P4 | **Open and closed loop** | The same loop serves files, live streams, and robots whose actions change the next observation |
| P5 | **Location-agnostic compute** | Training and inference run here or elsewhere behind the same contract; no cloud SDK outside its adapter |
| P6 | **Training ⟂ inference** | They meet only at the `ModelArtifact`. `inference` never imports `learning` or PyTorch; a native PyTorch runtime is one adapter among others |

---

## 2. Layers & Dependency Direction

```text
  apps/        read configuration, build the parts, run a flow          ◀── projects/<name>: parts named in a config
   │     │
   │     └──────────▶ adapters/   cameras, files, runtimes, cloud, label tools, robots, metrics
   ▼                       │
  modules/  8 modules      │      each with one contract; states what it needs as ports
   │                       │
   └────────▶ shared/ ◀────┘      types, errors, pure helpers; standard library and numpy only
```

- Modules and adapters never import each other. A module declares a port, an adapter fits it, an app connects the two.
- The only imports between modules are `execution` → `safety` and `execution` → `reasoning`.
- The framework never imports a project. An app loads a project's part only because a configuration names it (§6).
- Which library may be used where is an active rule: [`AGENTS.md`](../AGENTS.md) §2 (dependency tiers).

### 2.1 Module map

| Module | Responsibility | Main functions |
|--------|----------------|----------------|
| [`data`](../contracts/data.md) | Recordings and labels → versioned datasets with known rights | `ingest`, `select_for_review`, `request_labels`, `build_version`, `check_use` |
| [`learning`](../contracts/learning.md) | Define and train models here or remotely; export. The only module that uses PyTorch (native PyTorch inference is an adapter) | `check_job`, `train`, `submit`, `collect`, `export` |
| [`optimization`](../contracts/optimization.md) | Make an exported model smaller or faster; prove equal results | `optimize`, `check_parity` |
| [`evaluation`](../contracts/evaluation.md) | Accuracy, latency, and the gate for a replacement | `pair_cases`, `evaluate`, `benchmark`, `gate` |
| [`inference`](../contracts/inference.md) | Run finished models: single, cascade, ensemble | `predict`, `cascade`, `combine` |
| [`safety`](../contracts/safety.md) | Judge results, choose reactions to errors, limit actions | `check`, `react`, `shield` |
| [`reasoning`](../contracts/reasoning.md) | Tracks, derived values, events, forecasts, proposals | `start`, `advance`, `finish`, `forecast` |
| [`execution`](../contracts/execution.md) | Run the steps in order; release everything at the end | `start`, `advance_step`, `run` |

Types that travel between them, units, errors, and logging: [`_shared.md`](../contracts/_shared.md).

---

## 3. The Two Flows and Who Runs Them
Both flows are **ordinary programs with a fixed order**. A person, a scheduler, or CI starts a command with a configuration
file; the same file, data, and code version give the same sequence of stages. No agent decides an order, starts a
stage, or approves a model.

| | Building a model | Running a model |
|---|---|---|
| Command | `visionarch build <config>` | `visionarch run <config>`, `visionarch serve <config>` |
| Code that holds the order | `apps/lifecycle/flow.py` | `modules/execution` (`run`, `advance_step`) |
| Rhythm | Hours to weeks, with waiting | Every frame, milliseconds |
| State between stages | A state file, saved after every stage | Memory of the running process |
| Result | A released `ModelArtifact` with its report | `StepRecord`s, events, or robot commands |

They meet at one point: a run configuration names a released model, for example `detector@3`. To try a candidate before
approving it, name the state file of its build; to use an external model, a YAML file that describes it.

### 3.1 Building a model

```text
  recordings ─▶ ingest ─▶ LABEL ─▶ WAIT_LABELS ─▶ TRAIN ─▶ WAIT_TRAINING ─▶ OPTIMIZE ─▶ EVALUATE ─┬▶ REJECTED
                  ▲       choose      person        build      remote          compress    parity,  │
                  │       steps       labels        dataset,   machine,                    accuracy,└▶ WAIT_APPROVAL
                  │                                 train,     export                      gate           │ person
                  │                                                                                       ▼
                  └───────────── steps worth labelling, from runs of the released model ◀───────────── RELEASED
```

| Stage | Calls | Waits for |
|-------|-------|-----------|
| `label` | `data.select_for_review`, `data.request_labels` | — |
| `wait_labels` | `data.collect_labels`, `data.build_version` | A person in the labelling tool |
| `train` | `data.check_use`, `learning.check_job`; then `learning.train` and `learning.export` here, or `learning.submit` | — |
| `wait_training` | `learning.collect`, `learning.export` | The training service; skipped for local training |
| `optimize` | `optimization.optimize` | — |
| `evaluate` | `inference.predict`, `optimization.check_parity`, `evaluation.evaluate`, `evaluation.gate` | — |
| `wait_approval` | `visionarch build approve` | **The developer.** A model that failed the gate cannot be approved |

- The command runs until a stage has to wait, saves the state, and ends. The next call continues there. A remote job
  whose ticket is saved is not submitted again. A crash repeats at most the stage that was running; a crash between
  sending a request and saving its ticket can therefore send it twice.
- A scheduler such as cron or CI may repeat the command; it needs no knowledge of the stages.
- Forbidden data or a wrong job ends in `rejected` before anything is trained or sent. Releasing means use inside the own
  systems; publishing a model outside also needs `license = open` on the artifact.
- Work that is not one of these stages has its own command: `visionarch ingest` takes in recordings (`data.ingest`),
  `visionarch evaluate` measures the accuracy of an existing model, and `visionarch bench` its latency.
- **No workflow engine for now.** One line of stages for one machine and one remote service does not need Airflow or Prefect.
  Reconsider when several experiments must run in parallel; the stage functions stay the same.

### 3.2 Running a model

```text
  source ─Observation─▶ predict ─Prediction─▶ safety.check ─Step─▶ reasoning.advance ─┬─StepRecord─▶ sink
    ▲                   (inference)                                                   │
    │                      │ error                                                    └─Action─▶ safety.shield
    │                      ▼                                                                         │
    │                   safety.react ─▶ retry │ switch │ hold │ miss │ stop                          ▼
    └──────────────────────────── the world changes (closed loop only) ◀─────────────────────── actuator
```

- `run` reads from a source until it ends or is told to stop. `advance_step` handles one observation for a caller that owns the
  loop: an HTTP server or a ROS 2 node.
- The HTTP server keeps one loop per source. `DELETE /v1/steps/{source_id}` ends a source and returns its closing events;
  an idle source ends when its place is needed, and all end with the server. Those closing events go to the log.
- The order is fixed. A configuration chooses the parts and their values, not the order.
- Every observation gives exactly one record, which says whether the prediction is new, held, or missing.
- However a run ends, the actuator is halted first, then the source and the sinks are closed.
- Pre- and post-processing belong to the codec of a model family, so scale and padding of an image never get lost
  between stages.
- Steps run one after another. A source that is faster than the model drops late frames itself, and says so.

### 3.3 The three design scenarios

| | A: video analysis | B: real-time perception | C: closed loop |
|---|---|---|---|
| Source | Video file | Camera | Simulator or ROS 2 |
| `predict` | Cascade: detector, then pose | Multi-head model and ensemble | Perception model |
| `reasoning` | Tracker, project analyzers | Tracker | State, policy, world model |
| End of a step | Record and events | Record within a deadline | Shielded action |

All three run on fakes (`tests/system/sil/`) and with a trained model on synthetic data
([`projects/shapes_demo/`](../projects/shapes_demo/)). No camera, ROS 2 node, or robot has been connected yet.

---

## 4. Folder Structure

```text
src/visionarch/
  apps/
    main.py                        the command line
    run/  serve/  lifecycle/       main.py (command), config.py (read and check), flow.py (order)
    ingest/  measure/              single commands: ingest; evaluate and bench
    settings.py, parts.py          reading a file; known parts and models by reference
    assembly.py                    configuration entry → part
  modules/<module>/                api.py, _ports.py, _funcs/
  adapters/<subject>.py            for example ort_runtime, media, files, registry
  shared/                          types.py, errors.py, funcs/
contracts/                         _shared.md and one file per module
projects/<name>/                   §5
tests/                             unit, contracts, integration, system, architecture
```

- PyTorch and other heavy libraries are optional extras. Installing the framework to run a model does not install them.
- `packages/visionarch-data` and `packages/visionarch-train` are replaced by the modules `data` and `learning`.

---

## 5. Project Spaces

```text
projects/<name>/
  pyproject.toml, lock file        own dependencies and environment
  configs/                         run and build configurations, domain values
  src/<package>/                   project-only rules, analyzers, codecs, metrics, adapters
  tests/  docs/  reports/
```

- Volleyball is the first project. Court geometry, jump height, and swing speed live there, not in the framework.
- Project code imports only the public symbols of the framework. The tests of the framework pass without `projects/`;
  the tests of the example projects run in a CI job of their own.
- Each project has its own lock file, because a shared one would force all projects onto the same library versions.
- The framework lock during project work is an active rule: [`AGENTS.md`](../AGENTS.md) §2.

### 5.1 When a part becomes a separate application
An external library is preferred when it is a market standard with a compatible licence and active maintenance. Otherwise a
part becomes its own application and repository when at least two hold: useful without this framework; conflicting
dependencies or environment; its own release cycle; its own interface or server. It connects through versioned files or an
API, never shared imports. Anything else is a small module behind the same contract.

---

## 6. Configuration and Assembly
1. **Load:** an app reads one versioned YAML file and names every mistake with its key.
2. **Build:** `assembly` turns each entry (`type`, `params`) into a part: a known name, or `<module>:<Name>` from the active
   project. An adapter validates its own `params`, so changing a library changes one entry.
3. **Check:** `execution.start` or `learning.check_job` confirms that the parts fit, before any data flows.
4. **Run** the flow.

The form and an example of a run configuration: [`_shared.md`](../contracts/_shared.md) §6. A build
configuration holds the sections `data`, `model`, `train`, `optimize`, and `limits` in one file, because model and training
settings always belong together. Configuration selects and sets values; logic is code.

---

## 7. Risks & Early Warnings
Design and engineering risks. Runtime AI failures and their defenses are catalogued in [`FAILURE_MODES.md`](FAILURE_MODES.md).

| # | Risk | Mitigation |
|---|------|------------|
| R1 | On Windows, a CUDA/cuDNN mismatch makes ONNX Runtime fall back to the CPU silently | The adapter verifies the active provider and raises `DependencyUnavailableError` |
| R2 | TensorRT engines depend on GPU architecture and version | The adapter's cache key holds model hash, GPU, version, and precision |
| R3 | Accuracy loss or NaN in FP16 and INT8 | `check_parity`, `gate`, and the finite check in `predict` |
| R4 | One step after another limits throughput | Measure first; overlapping steps would change `execution` inside, not its contract |
| R5 | Copies of large images cost time | Arrays are handed over as read-only views, not copied |
| R6 | Licences of models (Ultralytics is AGPL-3.0) | Permissive reference models only (D-005) |
| R7 | A slow model (VLM, hundreds of ms) blocks the loop | Run it as a second pipeline at its own rate; never inside a real-time step |
| R8 | Pose latency grows with the number of persons | `max_regions` and one batch per frame |
| R9 | Fakes hide what real libraries do | The first real adapter of each port runs the same contract tests as its fake |
