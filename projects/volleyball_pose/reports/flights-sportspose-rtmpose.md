# Flight phases on real pose-model keypoints, SportsPose videos (#99, #101)

Follow-up to [`flights-sportspose.md`](flights-sportspose.md), which used exact projections of the 3D joints. Here the
2D input is what the deployed model sees: **YOLOX-s + RTMPose-m (CUDA)**, the `model:` section of
`configs/track_pose_cuda.yaml`, run on the recorded frames. Heights are measured as decided in D-054: the CoM apex
above the floor, in world coordinates, through the dataset's camera calibration.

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
4. The keypoints are undistorted with the camera's lens model and `flight_phases` runs with that camera
   (`camera=`; world z up, floor at z = 0). Flights are matched to the 3D flights as before. Ground truth: the highest
   3D CoM, the highest wrist, and the hand (wrist extrapolated along the forearm by the analyzer's 0.37) above the
   floor during the flight.

## Keypoints
Subject found in 99.9 % of frames. Distance to the 3D reference, p50 / p90, fraction of box height:

| motion | all | head | arms | hips | knees | ankles |
|---|---:|---:|---:|---:|---:|---:|
| jump | 0.021 / 0.053 | 0.018 / 0.049 | 0.020 / 0.054 | 0.033 / 0.071 | 0.024 / 0.052 | 0.020 / 0.037 |
| volley | 0.019 / 0.050 | 0.016 / 0.050 | 0.019 / 0.054 | 0.027 / 0.057 | 0.021 / 0.046 | 0.017 / 0.033 |

About 2 % of the box height at the median (roughly 4 cm on a 1.8 m person); hips agree least, which is expected: the
COCO hip label sits on the outer hip, the mocap joint at the hip centre. Signed vertical offsets on `jump` (median,
positive = lower in the image): ankles +1.5 %, hips +0.5 %, shoulders −0.4 % of the box height.

## Heights above the floor (`jump`, 777 view-flights)
Errors are measured minus ground truth: bias = signed median; p50 / p90 of the absolute error, in cm.

| input | CoM apex, world | wrist peak, world | hand peak, world | CoM apex, gravity scale only |
|---|---:|---:|---:|---:|
| exact projection | +2.3 / 2.7 / 7.0 | +5.8 / 7.0 / 21.7 | +5.2 / 7.5 / 25.4 | +4.9 / 9.5 / 20.2 |
| exact + 1 % jitter | +2.2 / 2.9 / 6.9 | +7.4 / 8.1 / 23.5 | +7.5 / 8.9 / 26.4 | +4.8 / 9.8 / 20.5 |
| **RTMPose-m** | **+5.0 / 5.1 / 9.8** | **+9.4 / 10.2 / 28.9** | **+9.2 / 10.3 / 32.7** | −2.1 / 8.5 / 24.0 |

- **The jump height (F1) is within 5 cm with the real model**, and the error is mostly a constant: +5.0 cm bias,
  p90 9.8 cm. With exact keypoints it is 2.7 cm. The extra +2.7 cm most likely comes from the model's joint definitions (its ankle
  sits 1.5 % of the box lower than the mocap ankle, its hips differ): a per-model offset that can be measured, not
  tuned per clip.
- **World coordinates are what makes the floor reference work.** With the gravity scale alone, the same apex is off by
  8.5 – 9.8 cm at the median: the scale error (about 7 %) acts on the whole 1.3 m from floor to apex, and a single image
  does not say where the floor under the apex is.
- **Back-projecting the planted feet matters.** The first version back-projected the lower ankle's row at take-off:
  the lower ankle in the image is usually the nearer one, so the floor point came out too close to the camera
  (exact projections: +3.8 cm bias, 3.9 cm p50). The midpoint of both ankles while planted gives 2.7 cm. Ankle height
  above the floor (0.10 vs 0.12 m) changed the result by 0.1 cm.
- **Hand reach (F3) is approximate, as expected**: +9 cm bias, 10 cm p50, a long p90 (29 – 33 cm). The hand is not
  above the line between the feet (the arm reaches forward), and a fast swing at the top is sampled at a few frames.
  Exact keypoints already give +5 – 6 cm, so most of it is geometry, not the model.

## Auxiliary: timing and the rise from take-off

| input | GT flights | recall | false | T bias / p50 / p90 (ms) | gT²/8 bias / p50 / p90 (cm) | CoM rise gravity bias / p50 / p90 (cm) | plausible |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact projection | 777 | 96% | 2 | −19.7 / 24.1 / 68.1 | +2.6 / 3.9 / 9.7 | −0.3 / 4.3 / 12.2 | 85% |
| exact + 1 % jitter | 777 | 98% | 2 | −33.4 / 37.0 / 108.6 | +0.0 / 4.3 / 11.7 | −2.2 / 4.8 / 13.9 | 80% |
| **RTMPose-m** | 777 | **98%** | 2 | **−44.7 / 44.8 / 93.9** | **−1.1 / 3.1 / 9.1** | **−4.7 / 5.2 / 14.7** | **72%** |

`volley` has no complete flight in the indoor 3D data; the model input produced 17 false flights over its 784 views.

- **Detection holds on real keypoints**: 98 % of the view-flights found.
- **The flight is timed short at both ends**: take-off is detected 28 ms late (median; p10 – p90 5 – 62 ms) and landing
  14 ms early (−42 – +1 ms). The model's ankle sits lower than the mocap ankle and the contact level is crossed later
  on the way up and earlier on the way down. This is why heights measured from the take-off instant are auxiliary
  (D-054): the rise from take-off under-estimates by 4.7 cm because the reference point is taken too late, and the
  flight-time height looks good (3.1 cm) only because the short timing cancels the +5 cm landing-posture
  over-estimate of `g T²/8`.

## Consequences
- F1 needs a calibrated camera. On match footage that is the court calibration of #91; without it only the auxiliary
  gravity values are available.
- The take-off / landing timing bias (#91) has a first measured value with the real model.
- CPU pre-processing limited the inference (9 frames/s per process before parallelizing): the numpy bilinear resize
  of the full frame in the detector letterbox takes about 30 % of the time, decoding about 15 %. Same finding as
  `baseline.md`.

## Limits
- One person, a still camera, good light, a plain background: easier than match footage.
- The camera calibration here is the dataset's multi-camera calibration, better than a court calibration from clicked
  points will be.
- The reference is a triangulation of keypoints, so its own error and the joint-definition differences are inside all
  numbers; the hand ground truth uses the same forearm extrapolation as the analyzer.
- Ground-truth take-off and landing are thresholds on the 3D ankle (3 cm), not force-plate contact.
