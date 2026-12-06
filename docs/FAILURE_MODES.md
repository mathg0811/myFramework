# Failure Modes

Owner of the **framework-level catalogue of AI and runtime failures**: what can go wrong, how the system notices,
how it defends, and how tests reproduce it. Project-specific failure modes extend this catalogue in each project
(volleyball: [`projects/volleyball_pose/docs/failure-modes.md`](../projects/volleyball_pose/docs/failure-modes.md)).
Guardrail rules referenced here are defined in [`ARCHITECTURE.md` §5.7](ARCHITECTURE.md#57-guardrails-action-shield-and-fallback-coreguardpy).

Every guardrail, fallback, and failure-injection test must trace back to an entry here or in a project catalogue.
A failure mode without a defense must be marked **accepted** with a reason.

## 1. Entry Template
| Field | Meaning |
|-------|---------|
| ID | `FM-<layer>-<nn>` (framework) or `<PROJECT>-<nn>` (project) |
| Symptom | What the failure looks like in the output |
| Signal | What the system can measure to detect it |
| Defense | Guardrail rule, fallback action, or policy — and the verdict it produces |
| Injection | How a test reproduces it deterministically (usually through `FakeBackend` or a frame transform) |
| Milestone | When the defense is built (`docs/ROADMAP.md`) |

Verdicts follow `VerdictLevel`: **PASS**, **FLAGGED** (usable but marked unreliable), **REJECTED** (not usable → fallback).

## 2. Layers
| Layer | Code | Scope |
|-------|------|-------|
| Input | `IN` | Frames and timestamps before the model sees them |
| Perception | `PE` | What the model outputs: boxes, keypoints, scores |
| Runtime | `RT` | Numerics, backends, memory, model artefacts |
| Timing | `TI` | Latency, deadlines, queues |
| Action | `AC` | Actions proposed by a model (principle P2) — reserved for robotics |

## 3. Catalogue

### Input (`IN`)
| ID | Failure | Symptom | Signal | Defense | Injection | Milestone |
|----|---------|---------|--------|---------|-----------|-----------|
| FM-IN-01 | Corrupted / undecodable frame | Decode error, garbage pixels | Decoder error; all-constant frame | A source raises `SourceError` for one bad item (skipped and counted); the runner aborts after N consecutive failures. OpenCV cannot tell a broken tail from the end of a file — the video source reports the frame count it expected (`SourceInfo.length`) so a short read is visible | `ListSource(errors=...)`; truncated fixture video | M1 |
| FM-IN-02 | Timestamp discontinuity | Non-monotonic or jumping PTS; variable frame rate | PTS delta outside expected range | Sources emit monotonic times on one named clock; the video source derives them from the frame index (constant rate). Container-PTS validation for variable-rate input comes with live sources | Source contract suite (monotonic, one clock) | M1 (constant rate), Later (VFR) |
| FM-IN-03 | Mid-stream format change | Resolution or channel count changes | `Observation` metadata differs from `SourceInfo` | Re-validate at preprocess; REJECTED packet | Synthetic source switching resolution | M1 |
| FM-IN-04 | Motion blur | Smeared limbs at high speed | Low keypoint scores clustered on fast-moving joints | `keypoint_confidence`, `temporal_smoothness` | Motion-blur kernel transform | M5 |
| FM-IN-05 | Out-of-distribution input | New camera type, lighting, or domain | Shift in score distribution versus a reference window | Distribution monitor → FLAGGED (telemetry) | Replay a different camera-type subset | Later |

### Perception (`PE`)
| ID | Failure | Symptom | Signal | Defense | Injection | Milestone |
|----|---------|---------|--------|---------|-----------|-----------|
| FM-PE-01 | False positive (phantom object) | Box where nothing is | Low score; implausible geometry; burst in count | `confidence_floor`, `geometry_sanity`, `count_cap` | `FakeBackend` emits phantom boxes | M2 |
| FM-PE-02 | Missed detection | Object present, no box | Track disappears for a few frames (needs tracking) | Accepted until tracking exists; later gap filling | Drop boxes in `FakeBackend` | Later |
| FM-PE-03 | Duplicate detections | Two boxes on one object | High IoU between same-class boxes after NMS | `geometry_sanity` IoU de-duplication | `FakeBackend` emits near-duplicate boxes | M2 |
| FM-PE-04 | Hallucinated keypoint | Confident keypoint on an occluded or absent joint | Score vs. geometric plausibility mismatch; bone-length violation | `keypoint_confidence`, `bone_length_consistency` | Displace one keypoint, keep its score high | M5 |
| FM-PE-05 | Anatomically impossible pose | Bent-backwards knee, stretched limbs | Joint angles and limb ratios out of bounds | `bone_length_consistency` (2D); `joint_angle_limits` after 3D lifting (D-043) | Perturb keypoints beyond limits | M5 |
| FM-PE-06 | Left/right swap | Left and right limbs exchanged | Mirrored assignment matches the previous frame better | `lr_swap_check` (swap back) | Mirror L/R indices in one frame | M5 |
| FM-PE-07 | Temporal jitter / flicker | Keypoints jump between frames | Velocity / acceleration above physical bounds | `temporal_smoothness` | Add noise spikes to a keypoint track | M5 |
| FM-PE-08 | Keypoints mixed across people | One skeleton built from two people | Strong overlap between person boxes; bone-length violation | `crop_overlap`, `bone_length_consistency` | Overlapping boxes with mixed keypoints | M5 |
| FM-PE-09 | Unreliable small subject | Noisy keypoints on tiny persons | Person bbox height below threshold | `min_person_size` → FLAGGED | Downscale a fixture | M2 |
| FM-PE-10 | Identity swap | Two people's IDs exchanged across frames | Track-to-detection cost spikes | Box tracker `iou_tracker` with constant-velocity prediction (ADR-0002 S0); swap detection from cost spikes and appearance comes later in M7 | Swap two tracks | M7 |
| FM-PE-11 | Overconfident miscalibration | High scores on wrong outputs | Score vs. accuracy on the eval set | Calibration report per model; thresholds set per model, never global | Evaluation, not unit test | M3 |

### Runtime (`RT`)
| ID | Failure | Symptom | Signal | Defense | Injection | Milestone |
|----|---------|---------|--------|---------|-----------|-----------|
| FM-RT-01 | NaN / Inf output | Non-finite numbers, typically FP16 overflow | `isfinite` check | `ensure_finite` at the model boundary → `NumericalInstability` → fallback (`SWITCH_BACKEND` to FP32 / CPU, or `EMIT_EMPTY`) | `FakeBackend` emits NaN | M1 |
| FM-RT-02 | Silent backend downgrade | Requested CUDA, actually running on CPU | Active execution providers after load | `BackendUnavailable` at load — never silent (DP-4) | Mock provider list | M2 |
| FM-RT-03 | Precision drift | FP16 / INT8 accuracy lower than FP32 | Accuracy regression against FP32 on the eval set | Regression gate in benchmarks; precision recorded in `model_id`; FP16 vs FP32 equivalence test on a real model (`-m model`) | Evaluation, not unit test | M6 |
| FM-RT-04 | Artefact / contract mismatch | Wrong input size, layout, or skeleton definition | Manifest vs. actual `TensorSpec`; skeleton id mismatch | `ConfigError` / `ContractViolation` at load (fail fast) | Manifest with a wrong spec | M1 |
| FM-RT-05 | Out of GPU memory | Allocation failure mid-run | Allocation error; VRAM headroom below budget | Budget check at load; on error → fallback (`SWITCH_BACKEND`) and FLAGGED telemetry | Fake allocation error | M2 |
| FM-RT-06 | Backend crash / hang | Inference call raises or never returns | Exception; per-call timeout | `InferenceTimeout` → `RETRY` once → fallback | `FakeBackend` raises / sleeps | M2 |

### Timing (`TI`)
| ID | Failure | Symptom | Signal | Defense | Injection | Milestone |
|----|---------|---------|--------|---------|-----------|-----------|
| FM-TI-01 | Latency spike | Some frames much slower (contention, thermal throttling on a 44 W GPU) | Per-stage latency vs. budget (p99) | Real-time mode: deadline miss → `USE_LAST_GOOD` + FLAGGED; offline mode: record only | `FakeBackend` delay | M2 |
| FM-TI-02 | Unbounded queue growth | Memory climbs; latency grows | Queue depth telemetry | Bounded queues with explicit policy (`BLOCK` offline, `DROP_OLDEST` live) | Fast source, slow fake model | M1 |
| FM-TI-03 | Load-dependent latency explosion | Latency scales with persons in frame (top-down) | Person count per frame | `person_cap` | Frames with many persons | M2 |
| FM-TI-04 | Sink stall | Slow disk / network blocks the pipeline | Sink write latency; upstream queue depth | Sink runs in its own stage behind a bounded queue | Slow fake sink | M1 |

### Action (`AC`) — reserved
| ID | Failure | Defense | Milestone |
|----|---------|---------|-----------|
| FM-AC-01 | Unsafe action proposal (limits, workspace) | Mandatory action safety shield (P2) | Later |
| FM-AC-02 | Action rate / jerk violation | Rate limiter in the safety shield | Later |

## 4. Coverage Check
Every framework guardrail rule maps to at least one failure mode.

| rule_id | Failure modes |
|---------|---------------|
| `confidence_floor` | FM-PE-01 |
| `geometry_sanity` | FM-PE-01, FM-PE-03 |
| `class_allowlist` | FM-PE-01 |
| `count_cap` | FM-PE-01 |
| `person_cap` | FM-TI-03 |
| `numeric_sanity` | FM-RT-01 |
| `min_person_size` | FM-PE-09 |
| `keypoint_confidence` | FM-IN-04, FM-PE-04 |
| `crop_overlap` | FM-PE-08 |
| `bone_length_consistency` | FM-PE-04, FM-PE-05, FM-PE-08 |
| `joint_angle_limits` | FM-PE-05 — deferred until 3D lifting (D-043) |
| `lr_swap_check` | FM-PE-06 |
| `temporal_smoothness` | FM-IN-04, FM-PE-07 |
| `flight_trajectory` | volleyball VB-05 (project catalogue) |

**Measured**: `visionarch bench failures <config>` injects the keypoint failures above into synthetic tracks and
reports the detection rate per failure mode, the false-alarm rate on clean frames, and the guard latency (D-044);
the volleyball configuration's report is in `projects/volleyball_pose/reports/`.

**Accepted without defense for now**: FM-PE-02 (gap filling on top of tracking), FM-PE-10 (tracking exists, swap detection does not yet), FM-IN-05 (needs a reference distribution) — scheduled under *Later* in the roadmap.
