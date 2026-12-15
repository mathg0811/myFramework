# ADR-0002: Analysis stage, tracking, and volleyball attack metrics

- Status: **Accepted** by the developer, 2026-12-07 (adds a pipeline stage and `core` contracts, D-046)
- Issue: #75 · Decision: D-048 · Principles: P1, P3, P4, DP-5, DP-6, VISION north star (perception → reasoning → action)

## 1. Context
The developer fixed the first derived features of the volleyball project (D-048):

| # | Feature | Unit |
|---|---------|------|
| F1 | Jump height: the CoM apex above the floor, in world coordinates (D-054) | m |
| F2 | Jump height from the feet | m |
| F3 | Hand contact point (height of the hitting hand at contact; approximate, D-054) | m |
| F4 | Arm-swing speed (peak hitting-wrist speed) | m/s |
| F5 | Time from take-off to contact | s |
| F6 | Ball trajectory | px track, later m |

Every one of them is a function of **a person over time**, not of one frame. The framework has nothing for that
(conformance review 2026-12-06, drift #6):
- the pipeline ends at the guard — no stage reasons across frames;
- people are associated between frames by box IoU inside temporal guardrails only; there is no identity (FM-PE-10);
- results are in pixels; nothing converts to metres;
- `flight_trajectory` (VB-05) is blocked on the same take-off / landing detection that F1, F2, and F5 need.

What the footage looks like (the developer's clips, tier B per D-051): a camera at about chest height, roughly along the net
(the rally clip is handheld and pans),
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

### 2.2 Contracts (`core/analysis.py`)
An `Analyzer` declares `inputs` and `outputs` (named output → result kind, checked at assembly like a model's output
spec) and implements `update(AnalysisInput) -> Mapping[str, Result]`; `AnalysisInput` carries the observation, the
accepted predictions plus earlier analyzers' outputs, and `final` for the last observation of the stream (the stage
holds each record back by one observation so open phases close inside the stream, instead of a separate `flush`).
The exact contract is owned by `ARCHITECTURE.md` §5.13.
- **State is explicit and per source**; analyzers are deterministic given the same input sequence (replayable, testable).
- **Late emission is normal** (P3): an event is known only after it ends (landing ends a jump). Results carry the
  times *they describe* (`t_start`, `t_end`), independent of the observation that emitted them. A per-analyzer
  `max_delay_s` will bound the wait for live sources (not built yet: file runs need no bound).
- Analysis guards use the existing `Guardrail` / `Verdict` contract on analyzer outputs (e.g. a jump height outside
  a plausible envelope is FLAGGED with reasons, never silently dropped — DP-4).

### 2.3 New standard result kinds (`core/results.py`)
| kind | Fields | Purpose |
|------|--------|---------|
| `tracks` | `source_output`, `track_ids (N,)`, `hits (N,)`, `confirmed (N,)` | Identity for the N people (or objects) of one output in one frame |
| `events` | `event_type`, `track_id`, `t_start`, `t_end`, `values: Mapping[str, float]`, `units`, `uncertainty` | A phase with a duration (jump, swing, contact) and its measurements |

Measurements are fields of an event (F1 – F5 belong to a jump of one track); a standalone time series (F6) is a
`tracks` + `keypoints` / `detections` stream, so no third kind is needed now.

### 2.4 From pixels to the world: metric scale without trusting pixel ratios
A pixel ratio (body length in pixels / body height) is rejected as the primary scale (developer review, 2026-12-07):
perspective changes it with depth, a crouched or airborne body is not "standing height", and wide-angle lenses bend it.
Three sources that do not depend on body proportions, used together:
1. **Camera calibration from the court (per camera setup, once)**: court lines, the antennas, and the net top are
   *nominal* world geometry — each with a prior and a tolerance, never an absolute truth (developer, 2026-12-07):
   court 9 × 18 m with attack lines at 3 m (tight); antenna spacing 9.0 m (10 m in some Korean amateur setups — a
   per-camera setting); net top 2.43 m / 2.24 m with installation error of a few centimetres (loose). Clicking the
   visible points in one frame and solving for camera pose, focal length, and lens distortion **jointly and robustly**
   (PnP with per-point weights from the tolerances) yields reprojection residuals per reference: a reference that
   disagrees with the others is reported, down-weighted, and named — not silently trusted. A player's floor contact then has a
   3D position, and every vertical distance at that position has an exact metric scale — perspective is modelled, not
   ignored. The camera may move and the frame rate may vary (D-050): the calibration is carried from labelled frames
   to the others by tracked camera motion, and camera motion is removed before any gravity fit (#93).
2. **Gravity as the ruler (calibration-free)**: while airborne, any body point's vertical image motion is a parabola
   whose acceleration is *g*. The fitted acceleration in pixels/s² gives pixels per metre **at that player's depth**,
   and the flight time *T* gives the rise *h = g·T²/8*. Both use many frames of the flight, so one bad keypoint does not
   decide the result.
3. **Body height prior**: 1.79 m population default (developer, 2026-12-07; per-athlete heights when known) — used
   only as a weak prior and a plausibility check, never as the scale itself.

The agreement of (1), (2), and the CoM rise is reported with every jump and is the `flight_trajectory` evidence (VB-05).
Of all references only two are exact: **gravity** and **time** (the frame clock). Everything else is a prior with a stated tolerance.

### 2.4.2 Validation without a metric ground truth
Jump mats and phone apps vary from attempt to attempt and cannot be aligned with the footage, so there is no external
metric reference (developer, 2026-12-07). Validation therefore rests on:
- **Synthetic exact tests**: a simulated body point on a ballistic path, projected through a known virtual camera
  (perspective, depth changes, lens distortion, keypoint noise), checks the geometry code against exact answers —
  algorithm error is measured apart from model error.
- **Agreement of independent estimates**: gravity fit vs. flight time vs. court-calibrated CoM rise; the spread is the
  stated uncertainty.
- **Self-consistency**: a player's 3D standing height and bone lengths constant across frames and jumps; repeated jumps
  of one player within a plausible spread.
- **Plausibility ranges, as signals not truth**: typical jump rise of about 0.30 – 0.70 m (men) and 0.10 – 0.40 m
  (women); outside a wider envelope the result is FLAGGED with reasons, never clipped.
- **Timing against labels**: take-off, contact, and landing frames from the labelling tool are the one hand-made ground
  truth — exact to a frame, and enough to validate F5 and the flight time behind F1 / F2.
- Later, footage with published reference measurements (developer-sourced) as an extra, optional check.

### 2.4.1 Learned 3D, in stages (the path to a world model)
2D pixel motion cannot measure a swing toward the camera; the system has to estimate the body in 3D. Without a new
image model, in increasing cost:
- **Bone-length constraint**: limb lengths are constant, so a forearm that looks short in the image is pointing toward
  or away from the camera; the out-of-plane component follows from the length change (sign from temporal continuity).
- **2D → 3D lifting** of keypoint sequences (a small temporal model, e.g. MotionBERT-class): root-relative 3D joints;
  swing speed becomes a 3D speed. Runs on keypoints, not images — cheap on the reference laptop.
- **World-grounded human mesh recovery** (e.g. WHAM / GVHMR-class): 3D body, global trajectory, and foot contact in a
  gravity-aligned frame. Heavier, offline first; body-model licences (SMPL) restrict redistribution — checked before use.

Learning **without a dedicated image head**, as **one model with a shared encoder and metric heads** (D-055): the
encoder runs on *keypoint sequences* (later also ball detections) and reconstructs the 3D body and world state; the
heads read it and produce the metrics — F1 – F5, take-off / contact / landing events, foot-contact probability, and
later ball speed (F6). Physics supplies the training signal where labels are scarce — ballistic flight (constant
*g*), constant bone lengths, no foot sliding while in contact — as losses or as pseudo-labels, weighted by their
measured reliability.
- **Staged training**: the encoder is trained first (3D reconstruction alone); heads are added one at a time on it,
  frozen or lightly tuned, so one task cannot starve or shortcut another (jointly trained multi-head models often
  fail on task imbalance).
- **Each head is its own output contract** (P5): a head that does not learn is replaced by a single-purpose model
  without touching the others.
- **Analytic formulas stay**: computed on the encoder's 3D, they are the pseudo-labels of the heads and a cross-check
  of every head's output (a disagreement is FLAGGED), so the metrics remain explainable and testable.
- **Training data**: tier-B datasets (SportsPose 3D) may train it for non-commercial use; weights stay private (D-056).

### 2.5 Framework vs. project
| Framework (`src/visionarch`) — sport-agnostic | Project (`projects/volleyball_pose`) — volleyball |
|---|---|
| `Analyzer` contract, `AnalyzerChain`, the analyze stage | Attack event: take-off → apex → contact → landing |
| `tracks`, `events` result kinds and contract cases | Hitting-hand choice, contact detection (wrist apex; later ball proximity) |
| `analysis/tracking`: multi-object tracker (IoU + constant velocity, SORT-like; ByteTrack later) | Athlete list (heights), net height, per-camera notes |
| `ops/kinematics`: smoothing, finite differences, phase segmentation of a 1-D signal, ballistic fit | Analysis guard bounds for volleyball |
| `analysis/geometry`: camera from known world points (PnP), floor back-projection, gravity scale, flight-time height | Court and net geometry, athlete heights (default 1.79 m prior), reports of F1 – F6 |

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
| S0 | This ADR, contracts, analyze stage, `tracks` + tracker (FM-PE-10); **labelling tool** for event frames and court points | approval | contract suites; identity-swap injection |
| S1 | Camera from the court; jump events; F1, F2 by gravity fit, flight time, and CoM; `flight_trajectory` guard | S0; ~20 labelled attacks | labelled take-off / landing frames; agreement of the three heights |
| S2 | F3, F4, F5; 3D via bone-length constraint, then 2D → 3D lifting | S1 | labelled contact frames; swing speed toward vs. across the camera |
| S3 | F6 ball track; contact from ball velocity change; F3, F5 refined | S2; ball recall measured | labelled ball positions on sampled frames |
| S4 | Learned event model on keypoint sequences, trained on S0 labels + physics pseudo-labels; **semi-automatic labelling** (the system proposes event frames, the developer corrects) | S1 – S2 | held-out labelled attacks |

The labelling tool starts minimal (step through a clip, mark take-off / contact / landing per player, click court
points; output JSON next to the clip manifest, read by `visionarch-data`). From S1 on it pre-fills the system's own
proposals, so each later cycle needs only corrections (the M3 principle: the system selects and proposes, a human decides).

Each stage ends with a report under `projects/volleyball_pose/reports/` (numbers, uncertainty, failure cases), as M2 did.

## 4. Known limits (stated, not hidden)
- **Frame rate**: at 30 fps take-off and landing are each known to ±1 frame (±17 ms), so a 0.5 s flight gives ±~0.1 m
  in *g·T²/8*; peak swing speed is under-estimated by motion blur. 60 fps is the minimum for F4 and F5; 120 – 240 fps
  is better. Recording guidance goes into `docs/data-collection.md`.
- **2D until S2**: until 3D lifting lands, a swing toward or away from the camera is under-measured; F4 is reported
  with its viewing angle and flagged when the forearm's image length shrinks (foreshortening).
- **CoM** is approximated from 2D keypoints with segment-mass weights (Dempster / de Leva); hidden keypoints raise
  the stated uncertainty instead of being guessed (DP-4).
- **Wide-angle lenses**: distortion is estimated with the court calibration (S1); until then, measurements near the
  frame edge are flagged.

## 5. Alternatives considered
- **Compute features offline from the JSON-lines output** (a script after the run). Fast to start, but no live path,
  no contracts, no guardrails on derived values, and a second, unreviewed code base — rejected against the north star.
- **Put tracking and events inside the task model** (a "pose + track" composite). Mixes perception with reasoning;
  a model swap would drag the tracker along (P5) — rejected.
- **Tracking inside the guard stage** (as the IoU association is today). Guards judge, they do not produce new
  results; keeping them read-only keeps the safety layer simple — rejected; temporal guards will read track ids once S0 lands.

## 6. Developer answers (2026-12-07) and open questions
- Scale: no pixel-ratio scale; perspective must be modelled → §2.4. Flight time is welcome; CoM is noisy in dynamic
  motion, so it is one of three estimates, not the reference.
- Height prior: population mean 1.79 m; small errors are acceptable — first show the values fall in a credible range.
- Labels: a simple tool now; semi-automatic labelling later → §3 (S0, S4).
- 3D: needed eventually for the model to learn properly → §2.4.1.

- References: net height and antenna spacing vary by venue; combine several references with tolerances → §2.4.
- No jump mat or app reference: they are not repeatable → §2.4.2.

Open:
1. ~~Accept the analyze stage and the `tracks` / `events` kinds as `core` contracts?~~ Accepted, 2026-12-07.
2. ~~New recordings at 60 fps or higher, side-on to the attack, camera on a tripod?~~ No: none of these may be
   assumed (D-050, 2026-12-08); they remain preferences for precision.
