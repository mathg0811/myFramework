# Data Collection Guide — Volleyball Pose

How to collect clips for this project. Licensing tiers, storage, and the generic manifest fields are owned by
[`docs/DATA_POLICY.md`](../../../docs/DATA_POLICY.md); this guide only adds what is specific to volleyball.

## 1. What we want
**Attack sequences**, from the start of the approach to landing:
approach → take-off → airborne arm swing → ball contact → landing.
Later additions: jump serves, blocks, digs.

Diversity matters more than volume:
- several athletes, **left- and right-handed** (left/right limb swaps are a known pose-model failure)
- different camera angles and distances
- with and without net / blocker occlusion
- different lighting, venues, and jerseys

## 2. Track A — Self-recorded footage (tier A)

### Camera settings
Preferences for better precision, never requirements: the analysis must handle handheld footage, any frame rate,
and any viewpoint (D-050).

| Setting | Recommended | Why |
|---------|-------------|-----|
| Frame rate | ≥ 60 fps; a 120/240 fps subset if the phone supports it | Arm swing lasts only a few frames at 30 fps |
| Shutter speed | 1/1000 s or faster (pro/manual mode), with good lighting | Limits motion blur on the hitting arm |
| Resolution | 1080p minimum, 4K if available | Can always be downsampled later |
| Stabilization | Tripod if available; turn electronic stabilization off | EIS crops and warps the image; camera motion is estimated, but a still camera is more precise |
| Format | Keep the original file; working copies are made by the normalization adapter (D-052) | The original stays the hashed reference |

### Angles
1. **Side view** — perpendicular to the net at the attack line, 5–8 m away, camera at about 1.5 m height.
2. **Behind the end line** — similar to broadcast; elevated if possible.
3. **Diagonal (≈ 45°)**.

Frame the whole body **including the jump apex** (leave about 1 m above maximum reach).
If two or more phones record the same attack, start every camera before a visible and audible sync event
(a clap in view). Synchronized multi-view clips are valuable later for multi-camera observations and 3D (principle P1).

### People
- Every identifiable person who may appear in published material gives consent; record it in the manifest (`consent`).
- Use pseudonyms (`athlete: player-01`) for non-public people.

### Initial target
20–40 attack sequences, at least 3 athletes (left- and right-handed), at least 2 angles.

## 3. Track B — Broadcast clips (tier B)
- Use sources whose terms of service you can comply with; keep everything private (tier B). Never commit media.
- Good subjects: attackers with very different styles and handedness, e.g. a left-handed opposite and a right-handed outside hitter.
- Record the **camera type** of every clip — difficulty differs a lot:
  `end-wide` (main broadcast camera, small players), `side`, `close-up`, `replay`, `replay-slowmo`.
- Cut **2–5 s per clip**, from the start of the approach to landing, at the source's original resolution and frame rate.
- Initial target: 30–50 attack clips per athlete, mixed camera types.

## 4. Naming and storage
- Path: `$VISIONARCH_DATA/volleyball_pose/<tier>/<source_id>/<clip_id>.<ext>`
- Clip id: `vb-<tier>-<nnnn>` (e.g. `vb-a-0001`, `vb-b-0042`), never reused.
- Manifest: `projects/volleyball_pose/data/manifests/clips.yaml`

### Manifest entry
Generic fields come from `DATA_POLICY.md` §3; the volleyball-specific ones are `athlete` to `contact_time_s`.

```yaml
- id: vb-a-0001
  tier: A
  source: self-recorded
  license: CC-BY-4.0
  license_notes: ""
  sha256: "<sha256 of the stored file>"
  path: volleyball_pose/A/session-2026-12-06/vb-a-0001.mp4
  media: { width: 1920, height: 1080, fps: 120, duration_s: 4.2 }
  consent: "yes"
  added: 2026-12-06
  # volleyball-specific
  athlete: player-01          # pseudonym unless a public athlete in a tier-B source
  handedness: left            # left | right
  action: spike               # spike | jump-serve | block | dig
  camera: side                # end-wide | side | diagonal | close-up | replay | replay-slowmo
  contact_time_s: 2.85        # approximate time of ball contact within the clip
```

## 5. Labelling events and court points (ADR-0002, M7)
The attack metrics are validated against hand-labelled event frames — the one human ground truth (ADR-0002 §2.4.2):

```bash
uv run visionarch-data label --clip $VISIONARCH_DATA/volleyball_pose/A/<clip>.mp4     --venue projects/volleyball_pose/venues/indoor_men.yaml
```

The page opens in the browser (served on `127.0.0.1`, nothing leaves the machine) and saves to
`<clip>.labels.json` next to the clip, under the data root.
- **Events**: step to the frame (`←`/`→`, `Shift` for 10), optionally click the hitting hand, press `1` take-off,
  `2` contact, `3` landing. Use one player label per person (`p1`, `p2`, ...) and one attack number per attack
  (`N` for the next).
  - *Take-off*: the first frame with both feet off the floor. *Landing*: the first frame a foot touches the floor.
    *Contact*: the frame where hand and ball touch.
- **Court points**: once per camera setup, click the visible references of the venue profile (court corners,
  attack-line ends, net top and antenna tops). A different venue (women's net, antennas 10 m apart) gets a copy of
  the profile with its own geometry and tolerances.
- The browser must decode the clip; for an HEVC file it cannot play, label an H.264 copy with the same frame count.

Then solve the camera from the court points (at least 6, including the net or antenna tops):

```bash
uv run visionarch-data calibrate --labels $VISIONARCH_DATA/volleyball_pose/A/<clip>.mp4.labels.json \
    --venue projects/volleyball_pose/venues/indoor_men.yaml
```

It prints every reference's residual and marks the ones that disagree with the others (`OUTLIER`: a net set up at
the wrong height, a mis-clicked corner) — fix the click or the venue profile and run it again. The result,
`<clip>.mp4.camera.json`, is what `flight_phases` reads as `camera_file` to measure heights above the floor in metres
(D-054).

## 6. Checklist before adding a clip
- [ ] Tier and license determined; consent recorded for tier A
- [ ] Stored under `$VISIONARCH_DATA` (Linux filesystem), not in the repository
- [ ] `sha256` computed from the stored file
- [ ] Manifest entry added with every field filled in
