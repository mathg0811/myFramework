# Project: Volleyball Pose

The first project built on `visionarch` (D-015).

## Goal
Estimate the 2D pose of volleyball players — focused on attackers — more accurately than an off-the-shelf model,
while staying inside the edge latency and memory budget, and prove with evidence that the system catches the
model's failures.

Why volleyball: attack motions (approach, jump, airborne arm swing, contact, landing) are fast, extreme, often
occluded by the net and blockers, and rare in generic pose datasets — so pretrained models fail in visible,
measurable ways. Physics gives strong checks: bone lengths are constant, joints have limits, and an airborne
body's centre of mass follows a ballistic trajectory.

Then derive per-attack measurements from the poses (D-048): jump height (centre of mass and feet), hand contact
point, arm-swing speed, take-off → contact time, and the ball trajectory — design and stages in
[ADR-0002](../../docs/adr/0002-analysis-stage-and-attack-metrics.md), milestone M7.

## Pipeline
Video → person detection (YOLOX) → crops → pose (RTMPose, top-down, D-011) → guardrails → results.

What the guardrails must catch: [`docs/failure-modes.md`](docs/failure-modes.md).

## Success criteria
Milestones and exit criteria are owned by [`docs/ROADMAP.md`](../../docs/ROADMAP.md) (M2–M5). Project-specific targets
(accuracy gain, latency budget) are fixed there when the baseline is measured.

## Results

### Baseline inference (M2, #38, #45)
Pretrained YOLOX-s → RTMPose-m on one 1080p60 rally clip (8.6 persons per frame on average, 6–12), 300 frames × 3 repetitions,
saturated mode, reference laptop (Core Ultra 7 255H, RTX 4050 Laptop 6 GB, AC power).
Reports: [`reports/baseline.md`](reports/baseline.md) (comparison) and the `baseline-*.json` files.

| | CPU FP32 | CUDA FP32 | CUDA FP16 |
|---|---:|---:|---:|
| throughput (frames/s) | 0.89 | 6.96 | 6.18 |
| predict p50 / p95 (ms) | 1125 / 1430 | 141 / 192 | 158 / 208 |
| GPU memory peak (MiB, device-wide) | — | 592 | 406 |

What the numbers say:
- **On CUDA the pipeline is CPU-bound.** The GPU runs at about 30 % utilization and low clocks; per frame, YOLOX
  and RTMPose inference take about 50 ms together, while pre-processing (letterbox, person crops), post-processing,
  and Python overhead take the rest. FP16 therefore brings no speed-up, only less GPU memory.
- **FP16 is numerically safe here** (FM-RT-03): against FP32 on the same 300 frames, detections match with
  recall 0.9996 / mean IoU 0.9987, keypoints with mean OKS 0.9994 and 0.20 px mean displacement
  ([`reports/fp16-vs-fp32.md`](reports/fp16-vs-fp32.md)).
- The first run measured defects, not models: pre-processing copied the whole frame per person crop (#69). Fixing it
  raised CUDA throughput from 2.12 to 7.02 frames/s on the same machine state.
- **Machine state matters**: the same code once measured 4.02 frames/s in a slower laptop state. Compare runs only
  from one session, and repeat a run before trusting a difference.

### Tracking (M7 S0, #85)
Identity stability of `iou_tracker` on the same rally: [`reports/tracking-s0.md`](reports/tracking-s0.md). Letting only
confident boxes start tracks cut ids from 410 to 148 (about 11 people on screen); crossings at the net still break
identities (FM-PE-10).

Jumps on the same rally: [`reports/flights-s1.md`](reports/flights-s1.md). `flight_phases` found 30 flights; for the 23
that pass both plausibility checks, flight-time height and gravity-scaled CoM rise agree within 3.1 cm (median).
Against SportsPose 3D ground truth ([`reports/flights-sportspose.md`](reports/flights-sportspose.md)): 97 – 98 % of jumps
found. With the real pose model on the videos and the dataset's camera calibration
([`reports/flights-sportspose-rtmpose.md`](reports/flights-sportspose-rtmpose.md)): 98 % found, jump height (CoM apex
above the floor, D-054) within 5.1 cm at the median, hand reach within about 10 cm. Arm swings of standing serves
([`reports/swing-sportspose.md`](reports/swing-sportspose.md)): 93 % found, hand reach within 10.8 cm at the median;
one view sees about 80 % of the wrist speed, so single-view peak speed is an indicator (27 % median error).
The shared 3D encoder (D-055, [`reports/lift-sportspose.md`](reports/lift-sportspose.md)) reconstructs unseen people
within 67 mm (MPJPE, RTMPose input) and halves the serve's peak wrist speed error (14 % median, no bias).

## Data
Governed by [`docs/DATA_POLICY.md`](../../docs/DATA_POLICY.md). How to collect clips: [`docs/data-collection.md`](docs/data-collection.md).

| Source | Tier | Use |
|--------|------|-----|
| Self-recorded attack clips | A | Training, evaluation, public demos |
| Broadcast clips (e.g. international matches) | B | Private training and evaluation; published only as metrics and skeleton-only renderings |
| Research datasets (e.g. SportsPose, Volleyball group-activity dataset) | B | Per-license; eligibility checked before use |

## Layout
```
projects/volleyball_pose/
├── README.md            # this file
├── configs/             # pipeline, training, benchmark configs
├── data/manifests/      # clip manifests (no media)
├── docs/                # project docs (data collection, failure modes, results)
└── reports/             # evaluation and benchmark reports
```
