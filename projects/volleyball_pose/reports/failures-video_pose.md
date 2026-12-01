# Failure-injection report (synthetic tracks)

- Config: `configs/video_pose.yaml` (sha256 `38e1a55ebe1d`)
- Guardrails: `count_cap`, `keypoint_confidence`, `crop_overlap`, `lr_swap_check`, `temporal_smoothness`, `bone_length_consistency`
- Method: 200 tracks x 12 frames at 25 fps, keypoint noise 0.005 x height, seed 0

| scenario | failure modes | detection rate | caught by |
|---|---|---:|---|
| keypoint_spike | FM-PE-07, FM-PE-04 | 96.0% | `bone_length_consistency` 187, `crop_overlap` 13, `temporal_smoothness` 133 |
| stretched_limb | FM-PE-05 | 100.0% | `bone_length_consistency` 200, `crop_overlap` 14 |
| left_right_swap | FM-PE-06 | 100.0% | `crop_overlap` 14, `lr_swap_check` 200 |
| mixed_people | FM-PE-08 | 100.0% | `crop_overlap` 200 |

- **False alarms**: 4.75% of clean frames (114 / 2400; `crop_overlap` 114)
- **Guard latency** per frame: mean 459 µs, p95 732 µs
