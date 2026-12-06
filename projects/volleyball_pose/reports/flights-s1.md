# Flight phases on the tier-A rally (ADR-0002 S1, #89)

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
| 67 | 8.02 (481) | 0.399 | 0.195 | 0.230 | 0.264 | 0.92 | 1.6 | yes |
| 29 | 9.12 (547) | 0.763 | 0.713 | 0.681 | 0.692 | 1.25 | 1.6 | yes |
| 104 | 15.53 (932) | 0.533 | 0.349 | 0.318 | 0.709 | 0.82 | 13.6 | **no** |
| 104 | 18.23 (1094) | 0.555 | 0.378 | 0.420 | 0.380 | 0.98 | 1.2 | yes |
| 122 | 21.64 (1299) | 0.782 | 0.750 | 0.716 | 0.791 | 1.20 | 1.8 | yes |
| 125 | 21.90 (1314) | 0.657 | 0.529 | 0.546 | 0.536 | 1.12 | 2.0 | yes |
| 163 | 27.71 (1663) | 0.350 | 0.150 | 0.178 | 0.223 | 1.10 | 0.5 | yes |
| 180 | 31.23 (1874) | 0.406 | 0.202 | 0.235 | 0.269 | 1.04 | 0.8 | yes |
| 201 | 32.62 (1957) | 0.431 | 0.228 | 0.256 | 0.198 | 1.10 | 0.7 | yes |
| 180 | 35.33 (2120) | 0.959 | 1.127 | 1.621 | 2.834 | 0.16 | 16.0 | **no** |
| 230 | 39.72 (2383) | 0.593 | 0.431 | 0.461 | 0.443 | 1.06 | 0.9 | yes |
| 0 | 43.48 (2609) | 0.690 | 0.583 | 0.537 | 0.905 | 0.98 | 2.0 | yes |
| 277 | 47.54 (2852) | 0.491 | 0.295 | -1.737 | 3.975 | 0.03 | 0.6 | **no** |
| 263 | 49.42 (2965) | 0.262 | 0.084 | 0.065 | 0.126 | 0.94 | 0.6 | yes |
| 243 | 49.39 (2963) | 0.402 | 0.198 | 0.203 | 0.265 | 1.32 | 2.1 | **no** |
| 184 | 50.47 (3028) | 0.680 | 0.566 | 0.565 | 0.574 | 1.09 | 2.2 | yes |
| 298 | 51.67 (3100) | 0.314 | 0.121 | 0.111 | 0.155 | 0.91 | 0.7 | yes |
| 304 | 52.75 (3165) | 0.422 | 0.218 | 0.295 | 0.284 | 1.10 | 3.7 | yes |
| 292 | 52.95 (3177) | 0.520 | 0.332 | 0.271 | 0.258 | 1.22 | 4.0 | yes |
| 286 | 54.37 (3262) | 0.525 | 0.338 | 0.328 | 0.295 | 1.24 | 1.5 | yes |
| 334 | 63.24 (3795) | 0.326 | 0.130 | 0.092 | 0.142 | 1.15 | 1.4 | yes |
| 331 | 64.42 (3865) | 0.234 | 0.067 | 0.073 | 0.091 | 1.30 | 0.6 | yes |
| 374 | 65.13 (3908) | 0.275 | 0.093 | 0.042 | 0.132 | 0.98 | 1.3 | yes |
| 385 | 67.58 (4055) | 0.264 | 0.085 | 0.089 | 1.037 | 0.24 | 0.2 | **no** |

## What the numbers say
- **Two independent heights agree.** For the 19 plausible flights, the height from flight time alone and the CoM rise
  scaled by gravity differ by 3.2 cm at the median and 7.7 cm at most. Neither uses the court, the camera, or the
  stature prior.
- **The gravity scale is close to the stature scale.** Median ratio 1.10: the scale gravity reads off the CoM is
  10 % larger than box height / 1.79 m. A box in a ready stance is shorter than the standing stature, so a ratio
  slightly above 1 is expected; the court calibration will separate the two.
- **The highest jumps are spikes.** The three largest plausible flights (tracks 29, 122, 184: 0.57 – 0.75 m by flight
  time) were checked frame by frame: approach, arm swing, and contact at the net. Flight-time heights of spikers in
  this range match the developer's reference (men 30 – 70 cm, used as a reference only).
- **The checks catch what they should.** Of the five flagged flights, three were inspected: a blocker's real jump
  whose box was disturbed by a crossing player (track 180 at 35.3 s: scale ratio 0.16, residual 16 px), a person at
  the back half hidden by a player in front (track 277: negative CoM rise, ratio 0.03 — not a jump), and a setter's
  jump set with mislocated ankles (track 104 at 15.5 s: residual 13.6 px).
- **Most candidates are rejected before they become events.** 46 were lost with their track mid-flight, 41 were
  shorter than 0.2 s, 7 lasted longer than 1.2 s, 3 did not fall like a body in free flight.

## Limits
- **Biased timing.** The contact level is crossed after the real take-off and before the real landing; for a 0.5 m
  jump this shortens T by about 25 ms and the height by about 4 cm (the unit test computes the exact amount). The
  labelled take-off and landing frames (#78) will measure the real bias.
- **Lost tracks lose jumps.** 46 flights ended with their track — jumps at the net are where identities break
  (FM-PE-10). Better association is the largest lever on recall.
- **Perspective.** Moving in depth shifts the ground row; the court calibration (S1, needs labelled court points)
  removes it and turns the stature prior into a measurement.
- **No recall figure.** How many jumps were missed is unknown until attacks are labelled.
