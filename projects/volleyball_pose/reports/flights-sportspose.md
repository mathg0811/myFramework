# Flight phases against SportsPose 3D ground truth (ADR-0002 S1, #95)

**Data**: SportsPose (Ingwersen et al., *SportsPose: A Dynamic 3D Sports Pose Dataset*, CVSports 2023; academic use
only, tier B per D-053). 26 sessions (22 indoors, 4 outdoors); 3D COCO-17 joints in metres at about 90 fps; seven
calibrated cameras per session; 130 `jump` and 132 `volley` sequences. Only aggregate metrics are published here.

**Method** (`scripts/eval_sportspose_flights.py`, CPU only, about 30 min):
1. *Ground truth from 3D*: flights where the lower ankle is more than 3 cm above its median height; jump height =
   rise of the 3D centre of mass (same segment model) from take-off to apex; flight time between the crossings.
2. *2D input*: the 3D joints projected through each camera with its lens distortion, turned upright as the videos
   are; seven views of every flight. Optional Gaussian noise per keypoint and frame, as a fraction of the box height
   (0.5 – 1 % is the jitter of a pose model like RTMPose on a clean view).
3. `flight_phases` (defaults, stature prior 1.79 m) on each view; events matched to ground truth by time overlap.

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
| jump | 0.000 | 917 | 96% | 1 | -19.1 / 22.7 / 68.1 | +2.7 / 4.0 / 8.9 | -0.1 / 4.2 / 11.5 | 88% |
| jump | 0.005 | 917 | 97% | 1 | -24.0 / 26.3 / 79.1 | +1.9 / 4.0 / 9.5 | -0.8 / 4.4 / 11.6 | 89% |
| jump | 0.010 | 917 | 98% | 2 | -33.6 / 35.9 / 101.5 | +0.3 / 3.8 / 11.1 | -2.2 / 4.7 / 13.4 | 85% |
| volley | 0.000 | 7 | 14% | 8 | -42.9 / 42.9 / 42.9 | -9.0 / 9.0 / 9.0 | -6.4 / 6.4 / 6.4 | 100% |
| volley | 0.005 | 7 | 14% | 11 | -29.1 / 29.1 / 29.1 | -8.3 / 8.3 / 8.3 | -4.5 / 4.5 / 4.5 | 100% |

What the numbers say:
- **Jumps are found.** 96 – 98 % of the 917 view-flights, with at most 2 false flights in the same sequences.
- **Gravity gives an unbiased metric height.** The CoM rise scaled by gravity alone (no camera, no court, no
  stature) is within 4.2 – 4.7 cm of the 3D rise at the median, with a bias under 2.5 cm at every noise level.
- **Flight time gives the height to about 4 cm.** Timing at the contact level slightly shortens T (−19 to −34 ms),
  which roughly cancels the landing-posture over-estimate above.
- **Noise costs little.** 1 % of box jitter adds about 13 ms of timing spread (p50) and under 1 cm of height spread.
- **`volley` has almost no jumps** (one flight, seen by seven cameras, in 132 sequences); its 8 – 14 false
  flights out of 924 views are small hops.
- **The plausibility check holds**: 85 – 89 % of true jumps pass it.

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
