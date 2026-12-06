# ADR-0002: Analysis stage, tracking, and volleyball attack metrics

- Status: **Proposed** (waits for the developer, D-046: it adds a pipeline stage and `core` contracts)
- Issue: #75 · Decision: D-048 · Principles: P1, P3, P4, DP-5, DP-6, VISION north star (perception → reasoning → action)

## 1. Context
The developer fixed the first derived features of the volleyball project (D-048):

| # | Feature | Unit |
|---|---------|------|
| F1 | Jump height from the centre of mass (CoM) | m |
| F2 | Jump height from the feet | m |
| F3 | Hand contact point (height of the hitting hand at contact) | m |
| F4 | Arm-swing speed (peak hitting-wrist speed) | m/s |
| F5 | Time from take-off to contact | s |
| F6 | Ball trajectory | px track, later m |

Every one of them is a function of **a person over time**, not of one frame. The framework has nothing for that
(conformance review 2026-12-06, drift #6):
- the pipeline ends at the guard — no stage reasons across frames;
- people are associated between frames by box IoU inside temporal guardrails only; there is no identity (FM-PE-10);
- results are in pixels; nothing converts to metres;
- `flight_trajectory` (VB-05) is blocked on the same take-off / landing detection that F1, F2, and F5 need.

What the footage looks like (tier-A clips, 2026-12-06): a fixed camera at about chest height, roughly along the net,
1080p at 60 fps (rally) and 30 fps with a wide-angle lens (drill). The ball is about 20 px wide at 1080p.

## 2. Decision

### 2.1 A fourth stage: analyze
```
source ──Q──▶ predict ──Q──▶ guard ──Q──▶ analyze ──Q──▶ sink(s)
                                         (AnalyzerChain: tracker → event detectors → measurers → analysis guards)
```
- Optional: a config without `analyzers` assembles the M2 pipeline unchanged.
- The analyze stage sees only **accepted** results (after the guard): reasoning never runs on rejected outputs.
- Its outputs are added to the same `ResultRecord` under named outputs, so every existing sink writes them.

### 2.2 Contracts (`core/analysis.py`, new)
```python
class Analyzer(Protocol):
    analyzer_id: str
    consumes: frozenset[str]            # result kinds it reads (from the model or from earlier analyzers)
    produces: Mapping[str, str]         # named output -> result kind, checked at assembly like a model's OutputSpec
    def update(self, record: AnalysisInput) -> Mapping[str, Result]: ...   # one observation, in order
    def flush(self) -> Mapping[str, Result]: ...                            # end of stream: close open events
```
- `AnalysisInput`: the observation's `obs_id`, `t`, accepted predictions, and the outputs of earlier analyzers in the chain.
- **State is explicit and per source**; analyzers are deterministic given the same input sequence (replayable, testable).
- **Late emission is normal** (P3): an event is known only after it ends (landing ends a jump). Results carry the
  times *they describe* (`t_start`, `t_end`), independent of the observation that emitted them. A per-analyzer
  `max_delay_s` bounds the wait (live use) and is reported.
- Analysis guards use the existing `Guardrail` / `Verdict` contract on analyzer outputs (e.g. a jump height outside
  0.05 – 1.40 m is FLAGGED with reasons, never silently dropped — DP-4).

### 2.3 New standard result kinds (`core/results.py`)
| kind | Fields | Purpose |
|------|--------|---------|
| `tracks` | `source_output`, `track_ids (N,)`, `ages (N,)`, `states (N,)` (tentative / confirmed / lost) | Identity for the N people (or objects) of one output in one frame |
| `events` | `event_type`, `track_id`, `t_start`, `t_end`, `values: Mapping[str, float]`, `units`, `uncertainty` | A phase with a duration (jump, swing, contact) and its measurements |

Measurements are fields of an event (F1 – F5 belong to a jump of one track); a standalone time series (F6) is a
`tracks` + `keypoints` / `detections` stream, so no third kind is needed now.

### 2.4 Scale: pixels → metres (`analysis/scale.py`)
The camera is not calibrated and players move in depth, so one scale per frame is wrong. Two independent estimates,
cross-checked:
1. **Body scale (per track)**: pixels per metre at the player's depth = the player's standing body length in pixels
   (median over standing frames) / the player's height (from the project's athlete list; a population default with a
   larger stated uncertainty otherwise). Valid for vertical motion at that depth — what F1 – F4 need.
2. **Flight time (calibration-free)**: a ballistic jump of flight time *T* rises *h = g·T² / 8*. No camera model at all.

The disagreement between (1)·CoM rise and (2) is reported with every jump and becomes the `flight_trajectory`
evidence (VB-05): physics checks the model, as VISION asks. Court-plane homography (floor lines) is **deferred** until
a feature needs horizontal distances (approach speed).

### 2.5 Framework vs. project
| Framework (`src/visionarch`) — sport-agnostic | Project (`projects/volleyball_pose`) — volleyball |
|---|---|
| `Analyzer` contract, `AnalyzerChain`, the analyze stage | Attack event: take-off → apex → contact → landing |
| `tracks`, `events` result kinds and contract cases | Hitting-hand choice, contact detection (wrist apex; later ball proximity) |
| `analysis/tracking`: multi-object tracker (IoU + constant velocity, SORT-like; ByteTrack later) | Athlete list (heights), net height, per-camera notes |
| `ops/kinematics`: smoothing, finite differences, phase segmentation of a 1-D signal, ballistic fit | Analysis guard bounds for volleyball |
| `analysis/scale`: body scale, flight-time height | Reports of F1 – F6 per attack |

Project code is a small package `projects/volleyball_pose/src/volleyball_pose/`, a uv workspace member that
imports `visionarch` and registers its analyzers through the existing registries; a config loads it with the existing `plugins` list. `visionarch` never imports it (same rule as ADR-0001).

### 2.6 The ball (F6)
The YOLOX detector is already an 80-class COCO model; `sports ball` (class 32) is computed and discarded today.
Stage 3 keeps it at **zero extra inference cost**: the top-down composite gains an optional `objects` output, a ball
tracker (constant-acceleration Kalman, gating by ballistic fit) runs as an analyzer. If recall on our clips is too low
(likely: small, blurred, overlapping hands), a dedicated ball model goes through M3 / M4 (P5: a config change).

## 3. Stages
| Stage | Delivers | Needs | Validated by |
|-------|----------|-------|--------------|
| S0 | This ADR, contracts, analyze stage, `tracks` + tracker, FM-PE-10 defense | approval | contract suites; identity-swap injection |
| S1 | Jump events; F1, F2 (body scale + flight time); `flight_trajectory` guard | S0, athlete heights | hand-labelled take-off / landing frames; flight-time vs. CoM agreement |
| S2 | F3, F4, F5 from pose only (contact ≈ hitting-wrist apex) | S1 | hand-labelled contact frames |
| S3 | F6 ball track; contact from ball velocity change; F3, F5 refined | S2; ball recall measured | hand-labelled ball positions on sampled frames |

Each stage ends with a report under `projects/volleyball_pose/reports/` (numbers, uncertainty, failure cases), as M2 did.

## 4. Known limits (stated, not hidden)
- **Frame rate**: at 30 fps take-off and landing are each known to ±1 frame (±17 ms), so a 0.5 s flight gives ±~0.1 m
  in *g·T²/8*; peak swing speed is under-estimated by motion blur. 60 fps is the minimum for F4 and F5; 120 – 240 fps
  is better. Recording guidance goes into `docs/data-collection.md`.
- **2D only**: arm swing toward or away from the camera is foreshortened; F4 is a lower bound unless the camera is
  side-on to the attack. 3D lifting stays *Later* (same reason as `joint_angle_limits`, D-043).
- **CoM** is approximated from 2D keypoints with segment-mass weights (Dempster / de Leva); hidden keypoints raise
  the stated uncertainty instead of being guessed (DP-4).
- **Wide-angle lenses** bend vertical lines near the frame edge; undistortion needs per-camera calibration (deferred;
  measurements near the edge are flagged).

## 5. Alternatives considered
- **Compute features offline from the JSON-lines output** (a script after the run). Fast to start, but no live path,
  no contracts, no guardrails on derived values, and a second, unreviewed code base — rejected against the north star.
- **Put tracking and events inside the task model** (a "pose + track" composite). Mixes perception with reasoning;
  a model swap would drag the tracker along (P5) — rejected.
- **Tracking inside the guard stage** (as the IoU association is today). Guards judge, they do not produce new
  results; keeping them read-only keeps the safety layer simple — rejected; temporal guards will read track ids once S0 lands.

## 6. Open questions (developer)
1. Accept the analyze stage and the two result kinds as `core` contracts?
2. Athlete heights for the tier-A clips (or accept the population default with its larger uncertainty)?
3. Ground truth: hand-label take-off / contact / landing frames for about 20 attacks (CVAT or a simple frame tool)?
   An independent jump-height reference (e.g. a jump-mat or a phone jump app) would validate F1 / F2 in metres.
4. New recordings at 60 fps or higher, side-on to the attack, camera on a tripod?
