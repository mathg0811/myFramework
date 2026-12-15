# Flight phases against SportsPose 3D ground truth (ADR-0002 S1, #95)

**Data**: SportsPose (Ingwersen et al., *SportsPose: A Dynamic 3D Sports Pose Dataset*, CVSports 2023; academic use
only, tier B per D-053). 26 sessions (22 indoors, 4 outdoors); 3D COCO-17 joints in metres at about 90 fps; seven
calibrated cameras per session; 130 `jump` and 132 `volley` sequences. Only aggregate metrics are published here.

**Method** (`scripts/eval_sportspose_flights.py`, CPU only, about 30 min):
1. *Ground truth from 3D*: flights where the lower ankle is more than 3 cm above its median height; jump height =
   rise of the 3D centre of mass (same segment model) from take-off to apex; flight time between the crossings.
2. *2D input*: the 3D joints projected through each camera (ideal pinhole: the lens distortion is what a real run
   removes first), turned upright as the videos are; seven views of every flight. Optional Gaussian noise per keypoint and frame, as a fraction of the box height
   (0.5 – 1 % is the jitter of a pose model like RTMPose on a clean view).
3. `flight_phases` (defaults, stature prior 1.79 m, the session's calibrated camera) on each view; events matched to
   ground truth by time overlap. Heights above the floor (D-054) against the highest 3D CoM, wrist, and hand.

The 2D keypoints are exact projections, so this measures the method — thresholds, landing detection, gravity fit,
perspective — not the pose model. The same run on real RTMPose keypoints:
[`flights-sportspose-rtmpose.md`](flights-sportspose-rtmpose.md).

## Ground truth itself
Over the 132 flights in 3D, `g T² / 8` exceeds the CoM rise by **5.1 cm** at the median (8.4 cm p90). People land
with bent knees, so the CoM is lower at landing than at take-off and the flight lasts longer than a symmetric
parabola: the flight-time method over-estimates the jump, here measured on real motion.

## Results (seven views per flight)
Errors are measured minus ground truth: bias = signed median; p50 / p90 of the absolute error.

| motion | noise (box fraction) | GT flights | recall | false | T bias / p50 / p90 (ms) | gT²/8 bias / p50 / p90 (cm) | CoM gravity bias / p50 / p90 (cm) | plausible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jump | 0.000 | 917 | 97% | 2 | -13.7 / 20.9 / 63.3 | +3.4 / 4.4 / 9.7 | +0.7 / 4.4 / 11.6 | 86% |
| jump | 0.005 | 917 | 97% | 2 | -19.1 / 24.0 / 73.7 | +2.7 / 4.2 / 10.2 | +0.0 / 4.7 / 11.7 | 86% |
| jump | 0.010 | 917 | 98% | 4 | -27.3 / 32.5 / 99.4 | +1.1 / 4.1 / 11.6 | -1.2 / 4.7 / 13.1 | 82% |
| volley | 0.000 | 7 | 14% | 7 | -23.9 / 23.9 / 23.9 | -8.0 / 8.0 / 8.0 | -5.2 / 5.2 / 5.2 | 100% |
| volley | 0.005 | 7 | 14% | 10 | -23.5 / 23.5 / 23.5 | -8.0 / 8.0 / 8.0 | -4.3 / 4.3 / 4.3 | 100% |

Heights above the floor (D-054), `jump`, bias / p50 / p90 in cm:

| noise | CoM apex, world | wrist peak, world | hand peak, world | CoM apex, gravity scale only |
|---:|---:|---:|---:|---:|
| 0.000 | +1.8 / 2.3 / 6.7 | +4.4 / 6.0 / 20.7 | +3.8 / 6.3 / 22.2 | +5.9 / 9.8 / 20.8 |
| 0.005 | +1.8 / 2.3 / 6.5 | +5.0 / 6.5 / 21.4 | +4.9 / 6.7 / 23.5 | +5.8 / 9.8 / 20.7 |
| 0.010 | +1.7 / 2.4 / 6.4 | +5.9 / 7.0 / 21.7 | +6.0 / 7.5 / 24.6 | +6.1 / 10.2 / 21.3 |

What the numbers say:
- **Jumps are found.** 97 – 98 % of the 917 view-flights, with at most 4 false flights in the same sequences.
- **The jump height (F1, D-054) is within 2.3 – 2.4 cm** at the median: the CoM apex above the floor in world
  coordinates, almost unaffected by keypoint jitter. The same apex from the gravity scale alone is off by about 10 cm.
- **Hand reach (F3) is approximate**: 6 – 7.5 cm at the median, long tails (p90 21 – 25 cm).
- **Gravity gives an unbiased rise from take-off** (auxiliary since D-054). The CoM rise scaled by gravity alone (no
  camera, no court, no stature) is within 4.4 – 4.7 cm of the 3D rise at the median, with a bias under 1.5 cm.
- **Flight time gives the height to about 4 cm.** Timing at the contact level slightly shortens T (−14 to −27 ms),
  which roughly cancels the landing-posture over-estimate above.
- **Noise costs little.** 1 % of box jitter adds about 12 ms of timing spread (p50) and under 1 cm of height spread.
- **`volley` has almost no jumps** (one flight, seen by seven cameras, in 132 sequences); its 7 – 15 false
  flights out of 924 views are small hops.
- **The plausibility check holds**: 82 – 86 % of true jumps pass it.

## What this evaluation changed
The first run used a fixed take-off row for the landing as well:

| motion | noise | GT flights | recall | false | T bias / p50 / p90 (ms) | gT²/8 (cm) | CoM gravity (cm) | plausible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| jump | 0.000 | 917 | 70% | 4 | -45.0 / 53.5 / 140.0 | -1.2 / 5.3 / 16.2 | -0.8 / 4.2 / 13.0 | 80% |

Jumps that move toward or away from the camera land on another image row (perspective), so with a fixed row they
landed early or never: per camera, recall ranged from 0 / 5 to 5 / 5. Landing is now detected when the foot stops
(speed over ≥ 1/30 s, confirmed on two frames) and timed at the contact level above the row where it stopped.

## Limits
- One person, no occlusion, a still camera: recall on match footage depends on tracking (FM-PE-10) and on removing
  camera motion (#93).
- Exact projections: pose-model errors other than random jitter (swapped legs, ankle drift on dark shoes) are not
  covered until the videos run through the model.
- Ground-truth take-off and landing are themselves thresholds on the 3D ankle (3 cm), not force-plate contact.
