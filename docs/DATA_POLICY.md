# Data Policy

Owner of: repository-wide rules for acquiring, storing, and publishing data (D-019). Project-specific sources are listed in each
project's documentation (for volleyball: [`projects/volleyball_pose/docs/data-collection.md`](../projects/volleyball_pose/docs/data-collection.md)).

## 1. Tiers
| Tier | What | Examples | May be published |
|------|------|----------|------------------|
| **A — Publishable** | Data we own or whose license allows redistribution and derivatives | Self-recorded footage (with consent), CC-BY / CC0 media | Raw clips, frames, annotations, trained weights, renderings |
| **B — Private research** | Data we may use but not redistribute | Broadcast footage, research datasets without redistribution rights, academic-only datasets | **Only** aggregate metrics and skeleton-only renderings (keypoints drawn on a blank background, no source pixels — the `video` sink with `mode: skeleton`) |

- A source's tier is fixed by its license, recorded in its manifest entry. When in doubt, it is tier B.
- Academic-only licenses (e.g. SportsPose) are tier B with extra terms; those terms are copied into the manifest entry's `license_notes`.
- Tier-B data may train models for non-commercial use (D-056); weights trained on any tier-B data are not published
  unless every contributing license allows it.
- Third-party pretrained weights: their license and training-data terms are recorded in the model manifest
  (`license`, `license_notes`; `ARCHITECTURE.md` §5.12) and shown by `visionarch models list`.
- Obtaining data must respect the source platform's terms of service.

## 2. Storage
- Raw data, frames, and annotation files are **never committed**. They live under the directory in the environment variable
  `VISIONARCH_DATA` (on the Linux filesystem, see `ENVIRONMENT.md` §5).
- Layout: `$VISIONARCH_DATA/<project>/<tier>/<source_id>/...`
- Annotation sets and COCO exports (they contain or point to frames) also stay under `VISIONARCH_DATA`. Only
  **dataset versions** — clip ids, splits, and hashes — are committed, under `projects/<name>/data/datasets/`.
- Configs address media as `data://<project>/<tier>/...`, resolved under `VISIONARCH_DATA`, so no committed config
  holds a machine-specific path.

## 3. Manifests
The repository stores **manifests only**, under `projects/<name>/data/manifests/*.yaml`, written by `visionarch-data ingest`
(validated by the `ClipEntry` contract, ADR-0001). One entry per file:

| Field | Description |
|-------|-------------|
| `id` | Stable identifier, e.g. `volley-a-0001` |
| `tier` | `A` or `B` |
| `source` | Where it came from (URL, dataset name, or `self-recorded`) |
| `license` | SPDX identifier or license name |
| `license_notes` | Extra terms (attribution text, academic-only conditions) |
| `sha256` | Hash of the stored file — guarantees reproducibility |
| `path` | Path relative to `$VISIONARCH_DATA` |
| `media` | Resolution, fps, duration |
| `consent` | For footage of people in tier A: consent recorded (yes / no / not required) |
| `added` | Date added |

## 4. Privacy
- Tier-A footage of identifiable people requires their consent before publication; bystanders are blurred or cropped out.
- Manifests contain no personal data beyond what the source itself publishes.
