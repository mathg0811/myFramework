# Roadmap

Owner of milestone definitions: goal, scope, and exit criteria, and of **which milestone is current**.
**Task status is not tracked here** — it lives in the GitHub issues assigned to each milestone
([`WORKFLOW.md`](WORKFLOW.md) §1). Release rules: [`WORKFLOW.md`](WORKFLOW.md) §6.

**Current milestone: M2 — Baseline Inference**

Status values: `Proposed`, `Planned` (accepted, not started), `Active`, `Started` (work that does not depend on the current
milestone began early, D-040), `Done`.

---

## M0 — Foundation · `Done`
**Goal**: every rule, decision, and design boundary needed to start coding is written down, so any agent can work from the documents alone.

Scope
- Document set with single ownership (`AGENTS.md` §3)
- Decisions D-001 onward; data policy; environments
- Failure-mode catalogue: framework-level and volleyball-specific (what the safety nets must catch)
- Volleyball project charter and data-collection guide

Exit criteria
- Documentation restructure merged (#10)
- Failure-mode catalogue merged (#12)
- Milestones M1–M6 accepted by the developer
- Branch protection configured for `main` and `dev` (developer action — not possible through the agent's API access)

## M1 — Core Skeleton · `Done` (v0.1.0)
**Goal**: the framework's contracts exist in code and a config-driven pipeline runs end to end with a fake model, on Linux and Windows CI.

Scope
- Package skeleton, tooling, CI on Linux + Windows (#3, done)
- Coverage gates (#15, done)
- `core` contracts for P1–P3 (`Observation`, open result kinds, `ActionResult`), contract suites, `FakeBackend` (#4, done)
- Typed configuration and assembly through registries (#20, done)
- Pipeline: packets, bounded queues, stages, runner, guard chain, per-stage metrics (#21, done)
- Video-file source and JSON-lines sink (#22, done)
- `visionarch run` end to end with `FakeBackend`; release `v0.1.0` (#23, done)

Exit criteria
- `uv run visionarch run <config>` processes a fixture video with `FakeBackend` and writes results
- CI green on Linux and Windows, including the end-to-end test
- `v0.1.0` released

## M2 — Baseline Inference · `Active`
**Goal**: real models run through the pipeline on CPU and CUDA, and the first numbers are measured.

Scope
- ONNX Runtime backend (CPU, CUDA EP; FP32 / FP16) with active-provider verification
- Detection adapter (YOLOX) and the top-down composite with pretrained RTMPose (#8)
- Basic guardrails: confidence floor, geometry sanity, person cap, numeric sanity
- Benchmark harness v1: per-stage latency (p50 / p99), throughput, VRAM, environment capture
- Latency and memory targets (NFRs) set from the measured baseline (D-045)

Exit criteria
- Pretrained pose runs on volleyball clips on CPU and CUDA with identical result schemas
- First benchmark report committed under the project's `reports/`

## M3 — Volleyball Data Engine · `Started`
**Goal**: a versioned, license-tracked volleyball dataset with a frozen evaluation set.

Scope
- Collection of tier-A (self-recorded) and tier-B clips with manifests (`DATA_POLICY.md`)
- Pseudo-labelling with a large teacher model; **guardrail signals select frames for human correction**
- Annotation tool and dataset versioning decided and set up
- Frozen evaluation set; baseline accuracy (OKS AP / PCK) of the pretrained model measured on it

Exit criteria
- Train / eval splits reproducible from manifests and hashes
- Baseline accuracy report committed

## M4 — Fine-Tuning · `Planned`
**Goal**: a fine-tuned pose model beats the pretrained baseline on volleyball, within the latency budget.

Scope
- Training image (Docker on WSL2), training recipe as config, mixed precision within 6 GB
- Export to ONNX with the model-artifact contract (manifest + evaluation report, P6)
- Deployment through the pipeline by config change only

Exit criteria
- Accuracy gain over baseline on the frozen eval set (target fixed at the end of M3)
- No regression beyond the M2 latency budget

## M5 — Safety Nets · `Started`
**Goal**: show that the architecture contains AI failures, with evidence.

Scope
- Domain guardrails: bone-length consistency, joint-angle limits, temporal smoothness, jump physics (centre-of-mass trajectory)
- Fallback policies: backend switch, last-good result, timeouts
- Failure-injection benchmark suite built from the failure-mode catalogue

Exit criteria
- Report: detection rate per failure mode, false-alarm rate, latency cost of the guardrails

## M6 — Optimization Phase 1 · `Planned`
**Goal**: measurable latency and memory gains from runtime optimization.

Scope
- TensorRT EP and/or native TensorRT backend with engine cache
- FP16 and INT8 (calibration) with accuracy-regression checks
- Buffer reuse in pre-processing; GPU self-hosted CI runner

Exit criteria
- Before/after benchmark report on the reference hardware
- Latency and memory targets of D-045 met: predict p95 ≤ 200 ms and GPU memory ≤ 1.5 GiB for top-down pose with CUDA
  at ≤ 10 persons per frame (baseline: [`projects/volleyball_pose/README.md`](../projects/volleyball_pose/README.md#results))

## M7 — Attack Metrics · `Planned`
**Goal**: per-attack measurements of volleyball players, derived across frames and checked by physics (D-048).

Scope ([ADR-0002](adr/0002-analysis-stage-and-attack-metrics.md) §3)
- S0: analyze stage, `Analyzer` contract, `tracks` / `events` result kinds, multi-person tracker (FM-PE-10), labelling tool
- S1: camera calibration from the court; jump events; jump height by gravity fit, flight time, and centre of mass; `flight_trajectory` guard (VB-05)
- S2: hand contact point, arm-swing speed, take-off → contact time; 3D from the shared keypoint-sequence encoder, metrics as its heads (D-055)
- S3: ball trajectory from the detector's ball class; contact refined by the ball
- S4: learned event model on keypoint sequences with physics pseudo-labels; semi-automatic labelling

Exit criteria
- Per-stage report on the developer's clips: values with uncertainty, agreement with hand-labelled event frames,
  and flight-time vs. centre-of-mass jump-height agreement

## Later (not yet scheduled)
- Phase 2 optimization: CUDA streams, IOBinding zero-copy, kernel fusion, C++ hot paths
- Robotics bridge: retarget volleyball motion to a simulated humanoid (MuJoCo / Isaac Sim)
- Small VLA in simulation with the action safety shield (P2, P4)
- Live sources (camera, RTSP), multi-camera observations, segmentation, VLM branch
- Jetson deployment
