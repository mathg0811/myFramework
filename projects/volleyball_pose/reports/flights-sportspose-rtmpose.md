# Flight phases on real pose-model keypoints, SportsPose videos (#99)

Follow-up to [`flights-sportspose.md`](flights-sportspose.md), which used exact projections of the 3D joints. Here the
2D input is what the deployed model sees: **YOLOX-s + RTMPose-m (CUDA)**, the `model:` section of
`configs/track_pose_cuda.yaml`, run on the recorded frames.

**Data**: SportsPose indoor videos (Ingwersen et al., CVSports 2023; academic use only, tier B per D-053). 22 sessions,
110 `jump` and 112 `volley` sequences, seven cameras each: 1,554 camera tracks, about 420,000 frames of 1920×1200 at
90 fps. Only aggregate metrics are published here. The outdoor videos are not used, so the exact-projection numbers
below are re-run on the same indoor subset.

**Method** (`scripts/eval_sportspose_rtmpose.py`; inference about 2.3 h on the reference laptop with six processes,
then the analysis from cached keypoints in minutes):
1. Each frame is turned upright (the videos are stored sideways) and passed through `TaskModel.predict`.
2. The subject is the detected person whose box overlaps most with the projected 3D joints (IoU ≥ 0.3). The 3D data only
   says *who* to follow; every keypoint comes from the model.
3. Keypoint distance to the projected 3D joints, as a fraction of the projected box height. The 3D joints are a
   multi-view triangulation, not a manual label: this is agreement with a reference, and it includes the difference
   between the two joint definitions.
4. `flight_phases` (defaults, keypoints with score < 0.3 marked invalid) on the subject's track; flights matched to the
   3D flights as before.

## Keypoints
Subject found in 99.9 % of frames. Distance to the 3D reference, p50 / p90, fraction of box height:

| motion | all | head | arms | hips | knees | ankles |
|---|---:|---:|---:|---:|---:|---:|
| jump | 0.021 / 0.053 | 0.018 / 0.049 | 0.020 / 0.054 | 0.033 / 0.071 | 0.024 / 0.052 | 0.020 / 0.037 |
| volley | 0.019 / 0.050 | 0.016 / 0.050 | 0.019 / 0.054 | 0.027 / 0.057 | 0.021 / 0.046 | 0.017 / 0.033 |

About 2 % of the box height at the median (roughly 4 cm on a 1.8 m person); hips agree least, which is expected: the
COCO hip label sits on the outer hip, the mocap joint at the hip centre. Signed vertical offsets on `jump` (median,
positive = lower in the image): ankles +1.5 %, hips +0.5 %, shoulders −0.4 % of the box height.

## Flights (`jump`, seven views per flight)
Errors are measured minus ground truth: bias = signed median; p50 / p90 of the absolute error.

| input | GT flights | recall | false | T bias / p50 / p90 (ms) | gT²/8 bias / p50 / p90 (cm) | CoM gravity bias / p50 / p90 (cm) | plausible |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact projection | 777 | 95% | 1 | −24.5 / 26.5 / 75.3 | +1.7 / 3.7 / 8.9 | −1.1 / 4.2 / 12.1 | 87% |
| exact + 1 % jitter | 777 | 97% | 2 | −39.0 / 40.5 / 112.7 | −0.6 / 4.1 / 11.7 | −2.9 / 5.0 / 14.1 | 85% |
| **RTMPose-m** | 777 | **98%** | 3 | **−49.3 / 49.4 / 97.2** | **−1.7 / 3.1 / 9.4** | **−5.4 / 5.7 / 15.0** | **78%** |

`volley` has no complete flight in the indoor 3D data; the model input produced 14 false flights over its 784 views
(the exact projections gave 8 – 11 on indoor + outdoor).

What the numbers say:
- **Detection holds on real keypoints.** 98 % of the view-flights are found, 3 false flights in the same sequences.
- **Flight-time height stays within about 3 cm** (p50 3.1 cm, bias −1.7 cm). This is luck, not design: the flight is
  timed 49 ms short, which cancels most of the +5 cm landing-posture over-estimate of `g T²/8` measured in
  `flights-sportspose.md`.
- **The flight is timed short at both ends**: take-off is detected 31 ms late (median; p10 – p90 10 – 64 ms) and landing
  16 ms early (0 – 43 ms). The model's ankle sits lower than the mocap ankle (+1.5 % of box height), and the contact
  level is crossed later on the way up and earlier on the way down.
- **Gravity-scaled CoM rise now under-estimates by 5.4 cm** (exact projection: −1.1 cm). The real keypoints cost
  about as much as 1 % jitter on timing, and more on the CoM: a systematic part (joint-definition offsets, shorter
  flight window for the parabola fit) adds to the random part.
- **The plausibility check rejects more true jumps**: 78 % pass, against 87 % on exact projections.

## Consequences
- The contact-level timing bias (#91) has a first measured value with the real model: take-off +31 ms, landing −16 ms
  at 90 fps. A correction is a calibration on labelled take-off / landing frames, not a hand-tuned constant.
- The headline "jump height within about 4 cm" stays true for the flight-time estimate with the real model (3.1 cm); the
  gravity-scaled CoM rise needs its −5 cm bias understood before it is quoted as a metric.
- CPU pre-processing limited the inference (9 frames/s per process before parallelizing): the numpy bilinear resize
  of the full frame in the detector letterbox takes about 30 % of the time, decoding about 15 %. Same finding as
  `baseline.md`.

## Limits
- One person, a still camera, good light, a plain background: easier than match footage.
- The reference is a triangulation of keypoints, so its own error and the joint-definition differences are inside the
  keypoint distances.
- Ground-truth take-off and landing are thresholds on the 3D ankle (3 cm), not force-plate contact.
