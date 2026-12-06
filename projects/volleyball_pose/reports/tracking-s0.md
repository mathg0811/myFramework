# Tracking on the tier-A rally (ADR-0002 S0, #85)

**Setup**: `configs/track_pose_cuda.yaml` on the 1080p60 rally clip (4,192 frames, 69.8 s), YOLOX-s → RTMPose-m on CUDA,
`iou_tracker` on the `pose` output. Reference laptop, commit of #80. Poses recorded once; tracker settings compared by
replaying the recorded poses (`scripts/replay_tracker.py`), so every setting sees identical detections.

**Scene**: 10.7 persons per frame on average (6 – 14): players on both sides, people at the bench and the side wall.

## Cost
The analyze stage takes 0.68 ms per frame at p50 (1.06 ms p95) next to 136 ms for prediction — negligible.

## Identity stability
No ground-truth identities exist, so stability is read from proxies (higher lifetime and share are better; the scene
has about 11 people, so the ideal id count is close to that).

| iou, max_age_s, smoothing, new_track_score | ids | median lifetime | person-frames in ≥ 5 s tracks | untracked boxes |
|---|---:|---:|---:|---:|
| 0.2, 0.5, 0.5, 0 (first defaults) | 410 | 0.63 s | 58.1 % | 0.0 % |
| 0.1, 2.0, 0.1, 0 | 226 | 1.77 s | 73.5 % | 0.0 % |
| **0.1, 2.0, 0.1, 0.6** (project config) | **148** | **2.51 s** | **77.5 %** | 3.5 % |

What the numbers say:
- **Spurious tracks come from the detector, not the matching.** Boxes that started a new track had a median score of
  0.37 (threshold 0.3) and overlapped an existing box with IoU 0.25 at the median: partly occluded players at the net
  and people off court flicker around the score threshold. Letting only boxes ≥ 0.6 start a track (weaker ones may
  continue one) removed a third of the ids and left 3.5 % of boxes untracked.
- **Velocity from 60 fps boxes is mostly jitter.** A smoothing weight of 0.1 beats 0.5 and 1.0 at every setting;
  the prediction still has to carry fast motion (approach, jump), which the unit tests cover.
- **Still far from one id per person.** 148 ids for about 11 people: identities break when players cross or hide
  behind each other at the net, which box overlap alone cannot resolve (FM-PE-10).

## Consequences for the attack metrics
- A jump (take-off → landing, ~0.5 – 0.8 s) usually fits inside one track (median lifetime 2.5 s), but an attack
  measured across a break would be split. S1 therefore measures per track segment and reports how many labelled
  attacks fall inside one track (against the hand labels from the labelling tool).
- Next tracking steps, in order of cost: pose-based association (keypoint similarity instead of box IoU), then a
  second matching pass for weak boxes (ByteTrack), then appearance features (ReID) — each behind the same `Analyzer`
  contract.
