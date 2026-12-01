# Run comparison

- Reference: `outputs/bench_pose_cuda.jsonl` (top_down[yolox-640x640+rtmpose-192x256])
- Candidate: `outputs/bench_pose_cuda_fp16.jsonl` (top_down[yolox-640x640-fp16+rtmpose-192x256-fp16])
- Observations compared: 300 (only in reference 0, only in candidate 0)
- The reference plays the role of truth: values measure agreement, not accuracy.

## `detections` (detections)

| metric | value |
|---|---:|
| observations | 300 |
| missing_in_candidate | 0 |
| kind_mismatch | 0 |
| reference_instances | 2589 |
| candidate_instances | 2589 |
| matched | 2588 |
| recall | 0.9996 |
| precision | 0.9996 |
| mean_iou | 0.9987 |
| mean_abs_score_delta | 0.0003 |
| max_abs_score_delta | 0.0103 |

## `pose` (keypoints)

| metric | value |
|---|---:|
| observations | 300 |
| missing_in_candidate | 0 |
| kind_mismatch | 0 |
| skeleton | coco17 |
| reference_instances | 2583 |
| candidate_instances | 2585 |
| matched_oks50 | 2582 |
| ap | 0.9900 |
| ap50 | 0.9900 |
| ap75 | 0.9900 |
| mean_oks | 0.9994 |
| pck_0.05 | 0.9990 |
| mean_displacement_px | 0.1983 |
| p95_displacement_px | 0.7890 |

