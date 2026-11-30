# Project: Volleyball Pose

The first project built on `visionarch` (D-015).

## Goal
Estimate the 2D pose of volleyball players — focused on attackers — more accurately than an off-the-shelf model,
while staying inside the edge latency and memory budget, and prove with evidence that the system catches the
model's failures.

Why volleyball: attack motions (approach, jump, airborne arm swing, contact, landing) are fast, extreme, often
occluded by the net and blockers, and rare in generic pose datasets — so pretrained models fail in visible,
measurable ways. Physics gives strong checks: bone lengths are constant, joints have limits, and an airborne
body's centre of mass follows a ballistic trajectory.

## Pipeline
Video → person detection (YOLOX) → crops → pose (RTMPose, top-down, D-011) → guardrails → results.

What the guardrails must catch: [`docs/failure-modes.md`](docs/failure-modes.md).

## Success criteria
Milestones and exit criteria are owned by [`docs/ROADMAP.md`](../../docs/ROADMAP.md) (M2–M5). Project-specific targets
(accuracy gain, latency budget) are fixed there when the baseline is measured.

## Data
Governed by [`docs/DATA_POLICY.md`](../../docs/DATA_POLICY.md). How to collect clips: [`docs/data-collection.md`](docs/data-collection.md).

| Source | Tier | Use |
|--------|------|-----|
| Self-recorded attack clips | A | Training, evaluation, public demos |
| Broadcast clips (e.g. international matches) | B | Private training and evaluation; published only as metrics and skeleton-only renderings |
| Research datasets (e.g. SportsPose, Volleyball group-activity dataset) | B | Per-license; eligibility checked before use |

## Layout
```
projects/volleyball_pose/
├── README.md            # this file
├── configs/             # pipeline, training, benchmark configs
├── data/manifests/      # clip manifests (no media)
├── docs/                # project docs (data collection, failure modes, results)
└── reports/             # evaluation and benchmark reports
```
