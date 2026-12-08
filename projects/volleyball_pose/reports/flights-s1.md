# Flight phases on the tier-B rally (ADR-0002 S1, #89)

**Setup**: the poses and tracks recorded for [`tracking-s0.md`](tracking-s0.md) (1080p60 rally, 4,192 frames,
YOLOX-s → RTMPose-m, `iou_tracker` with the project settings), replayed through `flight_phases` with its defaults
and a stature prior of 1.79 m (`scripts/replay_flights.py`, about 5 s on the CPU). No metric ground truth exists
for this clip; the numbers below are checked only against each other and against physics (ADR-0002 §2.4.2).

**What each flight carries**: the flight time T between the two crossings of the contact level (2 % of the box
height above the ground row); the height `g T² / 8` from T alone; the image scale at the player from a parabola fit
of the centre of mass (`g` is the only reference); with it, the CoM and foot rise in metres; and the gravity scale
divided by the scale the stature prior implies (box height / 1.79 m).

## Flights
A flight is marked plausible when the gravity scale lies within ±30 % of the stature scale and the CoM follows the
parabola within 5 px — two checks that do not depend on each other.

| track | take-off (s, frame) | T (s) | h = gT²/8 (m) | CoM rise (m, gravity) | foot rise (m, gravity) | gravity / stature scale | fit residual (px) | plausible |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 21 | 7.56 (454) | 0.200 | 0.049 | 0.298 | 0.542 | 1.37 | 1.0 | **no** |
| 67 | 8.02 (481) | 0.425 | 0.221 | 0.233 | 0.267 | 0.91 | 1.6 | yes |
| 29 | 9.12 (547) | 0.715 | 0.627 | 0.675 | 0.684 | 1.26 | 1.4 | yes |
| 72 | 9.47 (568) | 0.388 | 0.184 | 0.227 | 0.537 | 0.27 | 4.2 | **no** |
| 104 | 15.53 (932) | 0.381 | 0.178 | 0.156 | 0.303 | 1.91 | 13.4 | **no** |
| 94 | 15.90 (954) | 0.688 | 0.580 | 0.621 | 0.695 | 1.19 | 1.4 | yes |
| 104 | 18.23 (1094) | 0.561 | 0.386 | 0.424 | 0.384 | 0.97 | 1.3 | yes |
| 122 | 21.64 (1299) | 0.755 | 0.698 | 0.713 | 0.787 | 1.21 | 1.8 | yes |
| 125 | 21.90 (1314) | 0.660 | 0.534 | 0.546 | 0.536 | 1.12 | 2.0 | yes |
| 158 | 25.91 (1555) | 0.428 | 0.225 | 0.458 | 0.431 | 1.07 | 1.5 | yes |
| 163 | 27.71 (1663) | 0.369 | 0.166 | 0.177 | 0.222 | 1.11 | 0.5 | yes |
| 180 | 31.23 (1874) | 0.412 | 0.208 | 0.235 | 0.269 | 1.04 | 0.8 | yes |
| 182 | 31.62 (1897) | 0.747 | 0.684 | 0.678 | 0.897 | 0.98 | 2.0 | yes |
| 201 | 32.62 (1957) | 0.371 | 0.169 | 0.247 | 0.191 | 1.14 | 0.6 | yes |
| 180 | 35.33 (2120) | 0.521 | 0.332 | 0.369 | 0.415 | 1.12 | 0.9 | yes |
| 230 | 39.72 (2383) | 0.605 | 0.448 | 0.461 | 0.443 | 1.06 | 0.9 | yes |
| 0 | 43.48 (2609) | 0.659 | 0.533 | 0.530 | 0.891 | 0.99 | 1.8 | yes |
| 263 | 49.42 (2965) | 0.212 | 0.055 | 0.078 | 0.157 | 0.76 | 0.2 | yes |
| 243 | 49.39 (2963) | 0.427 | 0.223 | 0.203 | 0.265 | 1.32 | 2.1 | **no** |
| 288 | 49.68 (2981) | 0.653 | 0.523 | 0.613 | 0.557 | 1.04 | 1.2 | yes |
| 184 | 50.47 (3028) | 0.654 | 0.525 | 0.560 | 0.568 | 1.10 | 2.2 | yes |
| 298 | 51.67 (3100) | 0.318 | 0.124 | 0.111 | 0.155 | 0.91 | 0.7 | yes |
| 304 | 52.75 (3165) | 0.464 | 0.264 | 0.302 | 0.292 | 1.07 | 3.6 | yes |
| 292 | 52.95 (3177) | 0.526 | 0.339 | 0.271 | 0.258 | 1.22 | 4.0 | yes |
| 286 | 54.37 (3262) | 0.539 | 0.356 | 0.333 | 0.300 | 1.22 | 1.7 | yes |
| 286 | 57.97 (3478) | 0.215 | 0.057 | 0.019 | 0.246 | 0.47 | 1.6 | **no** |
| 189 | 59.39 (3563) | 0.225 | 0.062 | 0.087 | 1.879 | 0.11 | 0.8 | **no** |
| 334 | 63.24 (3795) | 0.313 | 0.120 | 0.090 | 0.136 | 1.20 | 1.2 | yes |
| 331 | 64.79 (3887) | 0.290 | 0.103 | 0.251 | 0.339 | 0.56 | 1.3 | **no** |
| 331 | 65.80 (3948) | 0.779 | 0.744 | 0.783 | 0.873 | 1.17 | 2.1 | yes |

## What the numbers say
Landing is detected from the stopping foot (#95): a fixed take-off row made jumps that move in depth land early or
never, which the SportsPose evaluation exposed ([`flights-sportspose.md`](flights-sportspose.md)).
- **Two independent heights agree.** For the 23 plausible flights, the height from flight time alone and the CoM rise
  scaled by gravity differ by 3.1 cm at the median. Neither uses the court, the camera, or the stature prior.
- **The gravity scale is close to the stature scale.** Median ratio 1.10: a box in a ready stance is shorter than
  the standing stature, so a ratio slightly above 1 is expected; the court calibration will separate the two.
- **The highest jumps are spikes.** Tracks 29, 122, and 184 (0.53 – 0.70 m by flight time) were checked frame by
  frame: approach, arm swing, and contact at the net.
- **The depth fix recovered a real jump and removed a false one.** The blocker's jump of track 180 at 35.3 s, flagged
  before (scale ratio 0.16), is now plausible (1.12, residual 0.9 px). The half-hidden person at the back (track 277),
  a false flight before, is no longer reported.
- **Seven flights are flagged**, not yet inspected. Most are short (0.20 – 0.29 s) with a scale far from the stature
  scale: likely steps or partly hidden feet.
- **Most candidates are rejected before they become events.** 49 were lost with their track mid-flight, 38 were
  shorter than 0.2 s, 5 lasted longer than 1.2 s, 3 did not fall like a body in free flight.

## Limits
- **Timing and landing posture.** Both ends are timed at the contact level, so T is the flight above it; people land
  with bent knees, which lengthens T. On SportsPose the two effects leave `g T² / 8` within a few centimetres of the
  3D CoM rise ([`flights-sportspose.md`](flights-sportspose.md)).
- **Lost tracks lose jumps.** 49 flights ended with their track — jumps at the net are where identities break
  (FM-PE-10). Better association is the largest lever on recall.
- **Camera motion.** This clip is handheld and pans; image motion of the camera enters the take-off detection and
  the gravity fit. Estimating and removing it is #93 (D-050).
- **No recall figure for this clip.** How many jumps were missed is unknown until attacks are labelled. On
  SportsPose (one person, nothing hiding the feet) recall is 96 – 98 %.
