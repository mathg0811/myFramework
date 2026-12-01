# Failure Modes — Volleyball Pose

Volleyball-specific failure modes. They extend the framework catalogue [`docs/FAILURE_MODES.md`](../../../docs/FAILURE_MODES.md)
(same template and verdict levels) and reference its entries instead of repeating them.

## 1. Where volleyball hurts pose models
An attack lasts about one second: approach, take-off, airborne arm swing, contact, landing. During that second the
hitting arm moves faster than any other body part, the body reaches poses rare in generic datasets, the net and
blockers cover parts of the body, and broadcast cameras often show players only a few dozen pixels tall.

## 2. Catalogue
| ID | Failure | Symptom | Signal | Defense | Injection / evaluation | Builds on | Milestone |
|----|---------|---------|--------|---------|------------------------|-----------|-----------|
| VB-01 | Net / blocker occlusion | Hidden arms or legs get confident but wrong keypoints | Joint inside the net zone or another player's box; bone-length violation | `keypoint_confidence` (occluded joints become *unknown*), `bone_length_consistency`, `crop_overlap` | Occlusion patches over limbs; eval subset of net-play clips | FM-PE-04, FM-PE-08 | M5 |
| VB-02 | Arm-swing motion blur at contact | Wrist / elbow jitter or drop-out around contact | Low wrist scores in the frames around `contact_time_s` | `temporal_smoothness`; frames flagged, not discarded | Motion-blur transform; eval subset around contact | FM-IN-04, FM-PE-07 | M5 |
| VB-03 | Left/right swap on rotating bodies | Hitting arm labelled as the other arm, especially for left-handed hitters and back views | Mirrored match to the previous frame; handedness from the manifest | `lr_swap_check` | Mirror L/R indices; left-handed subset | FM-PE-06 | M5 |
| VB-04 | Extreme airborne poses | Arched back, arm fully above head, legs folded — poses rare in training data | Joint angles near limits; low scores across the whole body | `bone_length_consistency` (flag; joint-angle limits need 3D lifting, D-043), fine-tuning on airborne frames (M4) | Eval subset: frames between take-off and landing | FM-PE-05 | M4 / M5 |
| VB-05 | Physically impossible flight | The body's centre of mass does not follow a ballistic path while airborne (e.g. hovers or jumps mid-air) | Residual of a constant-acceleration fit to the hip-centre trajectory during flight | `flight_trajectory` | Perturb hip keypoints during a flight phase | — | M5 |
| VB-06 | Tiny players in wide end-court shots | Noisy keypoints on far-side players | Person bbox height below threshold (`camera: end-wide` clips) | `min_person_size` → FLAGGED; accuracy reported per camera type | Eval subset by camera type | FM-PE-09 | M2 |
| VB-07 | Non-players detected | Referees, coaches, spectators, line judges produce skeletons | Person outside the court region | Project rule: court region filter (configurable court polygon; homography later) | Clips with visible bench / referee | FM-PE-01 | M5 |
| VB-08 | Crowded net (multiple blockers) | Skeletons mixed between attacker and blockers; person count spikes | Overlapping boxes; person count | `crop_overlap`, `person_cap` | Net-play clips | FM-PE-08, FM-TI-03 | M2 / M5 |
| VB-09 | Broadcast overlays and replays | Scoreboards, logos, picture-in-picture, slow-motion replays mixed into a clip | Clip metadata (`camera: replay*`); static overlay regions | Camera type recorded per clip; accuracy reported per camera type; overlay regions masked by config | Replay subset | FM-IN-05 | M3 |
| VB-10 | Pseudo-label errors (data engine) | Teacher model's labels are wrong, and training learns the error | Guardrail verdicts on teacher output; disagreement between teacher and student | Frames with FLAGGED / REJECTED teacher output go to human review first; reviewed frames form the eval set | Audit sample of auto-accepted labels | FM-PE-04 – FM-PE-07 | M3 |

## 3. How this catalogue is used
- **M2**: VB-06 and VB-08 basic defenses ship with the baseline; accuracy is always reported per camera type.
- **M3**: VB-09 and VB-10 drive the data engine — guardrail signals choose which frames a human corrects.
- **M4**: VB-04 defines the airborne subset that fine-tuning must improve.
- **M5**: every row becomes a failure-injection test; the report shows detection rate and false-alarm rate per row.
