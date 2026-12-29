# visionarch

**Everything is replaceable — including the contracts.**

**visionarch** is a framework for building AI perception pipelines — from camera frames to results a system can
measure, trust, and act on — running on edge hardware under real latency and memory budgets.

It is built on two commitments. **Everything is a module behind a contract**: models, runtimes, execution
environments, and the contracts themselves, each independent and replaceable. **Nothing is trusted until it is
verified**: every output passes guardrails, and every claim about the system is backed by a measured, repeatable
result.

Pipelines are assembled from configuration in projects on top of the framework. The first one measures volleyball
attacks — jump height, timing, contact — from ordinary video; the same core is designed to grow toward 3D
perception, multimodal video understanding, and robotic action, without being rewritten.

[![CI](https://github.com/mathg0811/myFramework/actions/workflows/ci.yml/badge.svg?branch=dev)](https://github.com/mathg0811/myFramework/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![import contracts](https://img.shields.io/badge/import%20contracts-5%20enforced%20in%20CI-2E7D32)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[Korean summary](README.ko.md)

---

## Design for what?

**For the seams.** AI systems rarely fail inside the model. They fail between components — in an unwritten
assumption about a frame rate, a coordinate frame, the meaning of a score. Write it down as a contract, and the
system refuses to run when it breaks.

**For change — of the interfaces, too.** Swapping a model is the easy part. Then the detector starts emitting masks,
the pose goes 3D, the output becomes an action. Parnas said to hide what is likely to change; in machine learning,
what changes most is the interface itself. So contracts are modules here: named, versioned, tested, and checked
at assembly.

**For environments that will never agree.** Every model worth using brings its own framework, Python, CUDA, and
packages. Components meet through serialized, versioned contracts — never shared imports — so none of them freezes
the rest on its oldest dependency.

**For speed.** Tracing requirements to design to tests is not distrust, and not ceremony. It is how you change
something on Tuesday and know by Wednesday what it touched.

**For evidence under uncertainty.** A model answers with a distribution, not true or false. That changes the form
of the proof, not the need for it: measured rates and errors on fixed data, for every version, compared with the
last. For AI, a reliable regression result is what a passing test suite is for software.

**For improving while running.** Put all of that together and a candidate — model, runtime, contract, or
environment — can run beside the live version on the same frames and be promoted on what was measured, not on
what was believed.

> *The model proposes, the system disposes.*

## The pipeline

```mermaid
flowchart LR
    SRC["Source<br/>video · camera · images"] -->|"Observation<br/>timestamped, multi-stream"| MODEL
    subgraph MODEL["Model — replaceable"]
        direction TB
        TASK["Task<br/>pre / post-processing"] --> BACKEND["Backend<br/>ONNX Runtime · CPU · CUDA"]
    end
    MODEL -->|"typed results"| GUARD["Guardrails<br/>physics · domain · confidence"]
    GUARD -->|"accepted"| ANALYZE["Analysis<br/>tracks · events · metrics"]
    GUARD -. "rejected, with a reason" .-> FALLBACK["Fallback policy"]
    ANALYZE --> SINK["Sinks<br/>JSON lines · rendered video"]
```

Every arrow is a typed contract in [`core/`](src/visionarch/shared/core/). A detector, a pose model, or a VLM plugs into the
same slot; the guard never assumes the model was right, and nothing downstream sees an output the guard rejected.

## How the boundaries are held

```mermaid
flowchart TB
    CLI["cli"] --> BENCH["bench"] --> BUILD["build"] --> CONFIG["config"] --> MODULES
    subgraph MODULES["modules and adapters — siblings; only pipeline uses guardrails"]
        direction LR
        PIPE["pipeline"] ~~~ RT["runtime"] ~~~ TASKS["tasks"] ~~~ IO["io"] ~~~ GR["guardrails"] ~~~ AN["analysis"] ~~~ TEL["telemetry"] ~~~ EV["evaluation"]
    end
    MODULES --> OPS["ops — pure numpy"] --> CORE["core — contracts only<br/>stdlib + numpy"]
    DATA["data engine · training"] -. "uses, never used by" .-> CORE
```

Each layer imports only the layers below it. This is not a convention: it is an
[import-linter contract](pyproject.toml) that fails CI when broken.

| Boundary | How it is held | Enforced by | The idea behind it |
|---|---|---|---|
| Dependencies point down, toward contracts | Modules depend on `core` Protocols; implementations are chosen by name from config and injected | import-linter layer contract | Dependency inversion (R. C. Martin); information hiding (Parnas, 1972) |
| Third-party libraries stay at the edge | onnxruntime, OpenCV, pydantic, … may be imported only by the adapter modules the contract names (ONNX Runtime: one backend; OpenCV: three I/O adapters) | import-linter forbidden contract | Ports and adapters (A. Cockburn) |
| Invalid states cannot be built | Results validate in their constructors, are immutable, and hold read-only arrays | constructors + contract tests | "Make illegal states unrepresentable" (Y. Minsky) |
| Extension without modification | New backends, result kinds, sources, and rules register by name and must pass the shared contract suite | a kind without contract cases fails the suite | Open–closed principle (B. Meyer) |
| Pure core, effects at the edges | Transforms, post-processing, and guard rules are deterministic functions; threads, files, and devices live at the edges | replay tests | Functional core, imperative shell (G. Bernhardt) |
| Training never leaks into inference | The two meet only at an artifact: ONNX model + manifest + evaluation report; the framework never imports the data engine | import-linter forbidden contract | Separation of concerns |
| Model output is never trusted | Guardrails return reasoned verdicts; actions require safety shields, or assembly fails | assembly-time checks | Fail fast; nothing silent |

The full set — structural principles P1–P6, design principles DP-1 – DP-9, and engineering rules — is in
[Architecture](docs/ARCHITECTURE.md) and [Engineering](docs/ENGINEERING.md); every decision and its reason is in
[Decisions](docs/DECISIONS.md).

## From requirement to evidence

<p align="center"><img src="docs/assets/requirement-to-evidence.svg" alt="Design descends from goal to requirements, design, and code; evidence rises from unit and contract tests to integration and failure injection to reports; each level is traced to its counterpart" width="820"></p>

Every guardrail and every failure-injection test must name the failure mode it defends against
([catalogue](docs/FAILURE_MODES.md)); every decision records its reason ([decisions](docs/DECISIONS.md)); every
change is an issue, a pull request, and — when it changes a rule — a superseding decision.

## Verified at every layer

| Layer | What it catches | How | Here |
|---|---|---|---|
| Architecture | a dependency in the wrong direction, a library outside its adapter | import contracts and an AST allowlist for `core`, on every pull request | 5 contracts + allowlist |
| Contracts | an implementation that breaks a contract | shared suites every result kind, backend, source, and sink must pass; a new kind without cases fails | `tests/contracts/` |
| Assembly | a stage that reads a contract nobody produces, a missing safety shield | checked before the first frame (fail fast) | `ConfigError` at build |
| Runtime | an implausible but well-formed model output | guardrails with reasoned verdicts; fallbacks | every frame |
| Guardrails themselves | a guard that misses what it claims to catch | seeded failure injection: detection and false-alarm rates | 96 – 100 % caught, 4.75 % false alarms |
| Outputs | a measurement that is precise but wrong | physics (gravity, flight time) and external 3D ground truth | jump height ≈ 4 cm (p50) |
| Performance | a regression hidden by a different machine | repeated benchmarks with the environment recorded in the report | versioned JSON reports |

## Change while running

```mermaid
flowchart LR
    OBS["Observations<br/>one stream"] --> PROD
    OBS --> CAND
    subgraph PROD["In service"]
        direction LR
        M1["model v1"] --> C1["contract v1"] --> G1["guardrails"]
    end
    subgraph CAND["Candidate"]
        direction LR
        M2["model v2"] --> C2["contract v2"] --> G2["guardrails"]
    end
    G1 --> OUT["outputs in use"]
    G1 --> CMP{"same frames,<br/>same checks:<br/>compare"}
    G2 --> CMP
    CMP -->|"better, on evidence"| PROMOTE["promote"]
```

How far this is built — the foundations are in place; running versions side by side is the next step:

| Capability | Status |
|---|---|
| Contracts as modules: result kinds registered by name, each with its own schema version and contract test suite | **built** |
| Wiring by declaration: every stage declares the contracts it reads and produces; assembly rejects a mismatch | **built** |
| Candidate vs. reference on the same input: agreement and benchmark reports (how FP16 was cleared) | **built, offline** |
| Models independent of the framework that trained them: ONNX + manifest + evaluation report | **built** |
| Separate distributions with their own dependencies; the framework never imports the data engine | **built** |
| Training stack pinned in its own image, apart from inference | decided |
| Each component in its own environment (Python, packages, CUDA), talking through serialized contracts | next |
| Regression gates: a candidate is blocked when a tracked rate or error leaves its recorded bound | next |
| Two versions of a contract side by side, with adapters between them | next |
| Candidate running beside the service on the live stream, promotion on measured evidence | next |

## What the structure buys

| Change | What is touched | What stays untouched |
|---|---|---|
| A newer detector or pose model | an ONNX file, its manifest, one config line | pipeline, guardrails, analysis |
| A new runtime (e.g. TensorRT) | one backend adapter, registered by name | tasks and everything above them |
| A new sport or domain | a project folder: configs, rules, venue geometry | the framework |
| Compute moves to a remote GPU | the backend's URI (P5) | the pipeline |
| Actions instead of labels (robotics, VLA) | an action result behind a mandatory safety shield (P2); closed-loop runner (P4) — designed for, not built yet | the result contracts |

## Measured, not claimed

From the first project, [volleyball pose](projects/volleyball_pose/README.md):

- **Guardrails catch injected failures**: 96 – 100 % of keypoint spikes, stretched limbs, left/right swaps, and mixed
  people, at 4.75 % false alarms and 0.46 ms per frame ([report](projects/volleyball_pose/reports/failures-video_pose.md)).
- **Jump height in world coordinates**: the centre-of-mass apex above the floor within 5.1 cm of 3D ground truth at
  the median (2.7 cm on exact keypoints), with the real pose model on 777 camera views of recorded jumps, 98 % of them
  found ([report](projects/volleyball_pose/reports/flights-sportspose-rtmpose.md)).
- **FP16 changes nothing that matters**: 99.96 % of detections agree with FP32 ([report](projects/volleyball_pose/reports/fp16-vs-fp32.md)).
- **An honest baseline**: 6.96 frames/s for top-down pose at 8.6 people per frame on a laptop GPU; the bottleneck is
  CPU pre-processing, which is the next target ([report](projects/volleyball_pose/reports/baseline.md)).

## Quick start
```bash
uv sync                                                 # Python 3.11 + all dependencies (uv.lock)
uv run visionarch run configs/demo_synthetic.yaml       # synthetic frames → fake detector → guardrails → JSON lines
uv run visionarch run configs/demo_pose_synthetic.yaml  # top-down pose (detector → person guards → pose), fake models
```
The demo needs no media or model files; results land in `outputs/`. Development commands:
[Environment §3](docs/ENVIRONMENT.md#3-toolchain).

## Start here
| | |
|---|---|
| Why and what | [Vision](docs/VISION.md) |
| Where we are | [Roadmap](docs/ROADMAP.md) |
| How it is built | [Architecture](docs/ARCHITECTURE.md) |
| What was decided | [Decisions](docs/DECISIONS.md) |
| How we work | [Workflow](docs/WORKFLOW.md) · [Engineering](docs/ENGINEERING.md) |
| First project | [Volleyball pose](projects/volleyball_pose/README.md) |
| AI agents | [AGENTS.md](AGENTS.md) |

## License
[Apache-2.0](LICENSE)
