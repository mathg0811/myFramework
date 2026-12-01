# Decision Log

Owner of: what has been decided, why, and when; and the open questions still waiting for a decision.
A row records the decision; the **current rule** lives in the owning document the row points to (`AGENTS.md` §4).
A decision with a long rationale or rejected alternatives gets an ADR in `docs/adr/NNNN-<slug>.md`, linked from its row.
To change a decision, add a new row and mark the old one `Superseded by D-xxx` — never edit history away.

Status values: `Accepted`, `Proposed` (awaiting the developer), `Superseded by D-xxx` (in whole or in part).

## Decisions
| ID | Decision | Rationale / Notes | Date | Status |
|----|----------|-------------------|------|--------|
| D-001 | Primary validation targets: **Windows + NVIDIA GPU** and **CPU**, validated side by side. Jetson etc. remain possible through structure only | Absorbed by the backend and device abstractions | 2026-11-16 | Accepted |
| D-002 | Language: **Python first, C++/CUDA later** | Lock contracts and tests in Python; replace only hot paths in Phase 2 | 2026-11-16 | Accepted |
| D-003 | First task: **object detection**, with task-agnostic result types and model interfaces so segmentation and VLM can follow | Results are a tagged union; generative loops are abstracted at the `TaskModel` level | 2026-11-16 | Superseded by D-028 in part (results are open, registered kinds) |
| D-004 | Primary input: **video files (reproducible tests)** | Default backpressure policy = BLOCK (lossless, deterministic). DROP policies for live sources are interface-only for now | 2026-11-16 | Accepted |
| D-005 | Reference models: **YOLOX + RT-DETR (detection)** plus **one human pose model** | Different architectures (CNN / Transformer) and tasks prove the model-agnostic boundary. Ultralytics (AGPL-3.0) excluded | 2026-11-16 | Accepted |
| D-006 | GPU runtime priority: **ONNX Runtime (CPU / CUDA / TensorRT EP) first**, native TensorRT backend later | Validate CPU and GPU paths with a single backend first | 2026-11-16 | Accepted |
| D-007 | Branching: **Git-Flow** with `main` / `dev` / `feature/*` / `release/*` / `hotfix/*` | Integration branch named `dev`. Rules in `docs/WORKFLOW.md` | 2026-11-16 | Accepted |
| D-008 | GPU CI: the developer's Windows GPU laptop as a **self-hosted runner** | CPU CI on GitHub-hosted runners; GPU jobs only via manual trigger or the `gpu-test` label, to avoid clashing with training. Assumes no outside contributors — revisit runner security when collaboration starts. Workflow and setup guide: #34 | 2026-11-16 | Accepted |
| D-009 | Package name: **`visionarch`** | Distinctive, short import path | 2026-11-17 | Accepted |
| D-010 | Toolchain: **Python 3.11 + `uv`**, `uv.lock` committed | Reproducible dependencies across laptop / CI / Jetson; `pyproject.toml` stays standard so pip remains possible | 2026-11-17 | Accepted |
| D-011 | Pose: **RTMPose, top-down** (detector → crop → pose) | Demonstrates model chaining. Latency scales with person count → per-frame person cap guardrail required | 2026-11-17 | Accepted |
| D-012 | Repository language: **English only**; Korean summary only in `README.ko.md` | Portfolio readiness; a single source avoids translation drift. Conversation may stay in Korean. Pre-policy commit history kept as-is | 2026-11-17 | Accepted |
| D-013 | License: **Apache-2.0** | Matches the Apache-2.0 reference models; permissive for portfolio use | 2026-11-17 | Accepted |
| D-014 | Adopt extensibility principles **P1–P6** (`docs/ARCHITECTURE.md` §1) | Keeps the core general enough for robotics/VLA and multimodal video while implementing one target at a time | 2026-11-17 | Accepted |
| D-015 | First project: **volleyball video pose estimation**, including data collection/curation and fine-tuning; robotics comes second | Builds on detection + pose + video files, fits the 6 GB VRAM budget, runs in CI without hardware | 2026-11-17 | Accepted |
| D-016 | Robotics: **simulation only** (e.g. MuJoCo / Isaac Sim) with small VLA models | No physical robot; 7B-class VLAs do not fit the target VRAM | 2026-11-17 | Accepted |
| D-017 | **Framework / project separation**, config-driven assembly (registry + typed YAML configs validated by pydantic) | Projects reuse the framework without modifying it; experiments are reproducible from config | 2026-11-17 | Accepted |
| D-018 | Environments: **training in Docker (WSL2 backend)**, development shell in WSL2, **inference and benchmarks native on Windows** | Details in `docs/ENVIRONMENT.md` | 2026-11-30 | Accepted |
| D-019 | **Tiered data policy**: tier A publishable, tier B private research use; raw data never committed, only manifests; tier B is published only as metrics and skeleton-only renderings | Respects copyright of broadcast footage and dataset licenses while keeping results demonstrable. Details in `docs/DATA_POLICY.md` | 2026-11-30 | Accepted |
| D-020 | **Single-source documentation**: `AGENTS.md` is the agent entry point (`CLAUDE.md` imports it); each topic has one owning document | Any agent can resume work from the documents alone; no drift between copies | 2026-11-30 | Accepted |
| D-021 | Work management: **GitHub Issues + Milestones only** (no Jira). Milestone content lives in `docs/ROADMAP.md`; GitHub milestones only group issues and link back | Solo developer + agent; an extra tool would add overhead and a second source of truth. Revisit if collaborators join | 2026-11-30 | Accepted |
| D-022 | **Milestone plan M0–M6** as defined in `docs/ROADMAP.md`; each milestone ends with a release | Accepted as a working plan; expected to change as we learn, through PRs to the roadmap | 2026-11-30 | Accepted |
| D-023 | **Failure-mode catalogue** split into framework (`docs/FAILURE_MODES.md`) and project catalogues; generic pose-physics guardrails live in the framework, domain rules (e.g. court region) in projects | Every guardrail and failure-injection test traces back to a named failure mode; projects extend without modifying the framework | 2026-11-30 | Accepted |
| D-024 | **No release for M0**; releases start with `v0.1.0` at the end of M1 | M0 is documentation only; a release should ship code | 2026-11-30 | Accepted |
| D-025 | Tooling baseline: `uv_build` backend, ruff, **mypy strict for the whole package and tests**, pytest, import-linter + `core` allowlist test; dev tools as a `dependency-group`, runtimes as mutually exclusive extras | Strictness is cheapest on an empty codebase; an allowlist catches any new third-party import in `core`, not only listed ones | 2026-11-30 | Accepted |
| D-026 | **Coverage gates** in CI: whole package ≥ 80 %, `visionarch.core` ≥ 90 % (branch coverage) | Makes "every feature ships with tests" enforceable; `core` is what every layer depends on | 2026-11-30 | Accepted |
| D-027 | **Data and training are split by single responsibility**, each module behind one interface; separate packages from the inference framework, which imports neither | Same discipline as the framework: swapping a training stack or labelling tool touches one adapter. Boundaries designed in #16 | 2026-11-30 | Accepted |
| D-028 | **Core contract design** (`docs/ARCHITECTURE.md` §5): `Observation` = named, typed streams with an `ObservationSpec` checked at assembly; **open result kinds** registered in a registry with a standard set; models return **named outputs** (`Prediction`); **mandatory `ActionShield`** for every action output (assembly fails without one); **`Metrics` contract in `core`**, implementations injected by the pipeline | Generalizes inputs and outputs for robotics / VLA (P1–P3) without cost to single-camera video; keeps the core closed to modification but open to extension; makes the safety guarantee structural; lets every layer report metrics without depending on a telemetry implementation | 2026-11-30 | Accepted |
| D-029 | **Design principles DP-1 – DP-9** and engineering rules with stable IDs (`docs/ENGINEERING.md`); documents reference rules by ID, never by position | Gives every module and every agent the same design direction (safety, generality, extensibility, single responsibility); IDs keep references valid when documents are reorganized | 2026-11-30 | Accepted |
| D-030 | **Delegated execution through M1**: the agent implements M1 module by module, one PR per issue, and merges each PR itself once CI is green | Architecture and process are agreed; per-PR reviews were slowing delivery. The developer reviews results and can revoke at any time | 2026-11-30 | Superseded by D-033 |
| D-031 | Video decoding: **`opencv-python-headless`** (Apache-2.0), imported only inside the video source adapter (DP-6) | No GUI dependencies on servers and CI; resolves the open question | 2026-11-30 | Accepted |
| D-032 | **Pipeline stage granularity**: source → predict → guard → sink; pre-processing, inference, and post-processing stay inside the task model | Only the model knows its geometry and generation loop; pipelined pre / infer / post is an M6 optimization via an optional staged contract | 2026-11-30 | Accepted |
| D-033 | **Delegated execution through M2** (extends D-030): one PR per issue, merged by the agent on green CI; includes the model fetch tool and the GPU runner workflow | Same mode worked for M1; GPU validation and benchmarks still need the developer's laptop | 2026-11-30 | Accepted |
| D-034 | **`visionarch.ops` layer** between the modules and `core`: pure numpy operations (box geometry, NMS, affine transforms) shared by sibling modules | `tasks` and `guardrails` both need NMS / IoU but may not import each other; `core` stays limited to contracts. Same allowlist as `core` (stdlib + numpy) | 2026-11-30 | Accepted |
| D-035 | **Composite task models** (closes #8): `TopDownPose` chains a detector and RTMPose as one `TaskModel` with two named outputs; person guardrails run between the models; internal verdicts surface through the optional `VerdictSource` contract; nested `TaskModel` / `list[Guardrail]` config sections | Keeps the pipeline unaware of chaining (DP-5) while keeping internal decisions visible (DP-4); generalizes to any detector → crop → second-model chain (ball tracking, VLA perception) | 2026-12-01 | Accepted |

## Open Questions
| Topic | Notes | Resolve by |
|-------|-------|------------|
| Training stack (MMPose/RTMPose vs alternatives) | MMPose/mmcv is version-fragile; pinned in the training image either way | Data/training design, M3 |
| Annotation tool and dataset versioning | Candidates: CVAT or Label Studio; DVC or manifest-only versioning | Data/training design, M3 |
| Access to academic-only datasets (e.g. SportsPose) | Requires a request from an academic address; eligibility to be confirmed against the license terms | Before M3 data collection |
