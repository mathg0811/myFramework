# ADR-0001: Data engine and training — module boundaries

- Status: **Accepted** for boundaries and contracts (D-042); **Proposed** for the tool choices in §6 (developer decision)
- Issue: #16 · Principles: P6 (training ⟂ inference), D-027 (single responsibility), DP-5/DP-6 (inject, adapters)

## 1. Context
M3 builds a volleyball dataset (collection, pseudo-labels, human correction, frozen eval set), and M4 fine-tunes a
pose model on it. Both must follow the same discipline as the inference framework: one responsibility per module,
one interface per module, third-party tools only behind adapters, and contracts that outlive any tool choice.

## 2. Packages and dependency direction
One repository, three distributions in a **uv workspace**:

```
src/visionarch/                 inference framework (exists) — imports neither package below
packages/visionarch-data/       visionarch_data   — data engine; may import visionarch
packages/visionarch-train/      visionarch_train  — training; may import visionarch and visionarch_data.contracts only
```

```
        visionarch_train ──► visionarch_data.contracts
               │                      ▲
               ▼                      │
          visionarch  ◄──────── visionarch_data
```

- `visionarch` never imports the other two (P6); import-linter enforces it in the root contract set.
- `visionarch_train` sees the data engine only through `visionarch_data.contracts` (dataset versions and
  annotations), never its modules: a dataset is an artefact, like a model.
- Heavy dependencies stay where they are needed: the training stack (PyTorch, MMPose) only in
  `visionarch-train`, installed inside the training image (D-018); the inference install never pulls them.
- Evaluation metrics are **not** duplicated: both packages use `visionarch.evaluation` (D-039).

## 3. Modules (one responsibility, one interface each)

| Package | Module | Responsibility | Input → Output |
|---------|--------|----------------|----------------|
| data | `contracts` | Types shared with training (no logic beyond validation) | — |
| data | `ingest` | Register media: hash, probe, tier, license → manifest entries | files → `ClipManifest` entries |
| data | `pseudo_label` | Run a teacher pipeline config through `visionarch` | clips → `AnnotationSet` (source `teacher`) + verdicts |
| data | `review_select` | Rank frames for human correction from guardrail verdicts and teacher uncertainty | annotations + verdicts → `ReviewQueue` |
| data | `labeller` | Event and court-point labelling page for attack metrics (ADR-0002, #78); stdlib HTTP server, no tool dependency | clip → `EventLabels` JSON |
| data | `annotation_io` | Adapter to the labelling tool (the only module that knows its format) | `ReviewQueue` ↔ tool tasks; tool export → `AnnotationSet` (source `human`) |
| data | `curate` | Merge annotation sources, split by clip, freeze the eval set | manifests + annotation sets → `DatasetVersion` |
| data | `export` | Write training formats (COCO keypoints JSON + frame images) | `DatasetVersion` → files |
| train | `recipe` | Typed training config (pydantic, like pipeline configs) | YAML → `TrainRecipe` |
| train | `trainer` | Adapter to the training stack | recipe + exported dataset → checkpoint |
| train | `export_model` | ONNX export + `ModelManifest` + evaluation report (P6) | checkpoint → model artefact |
| train | `evaluate` | Score a model artefact on a dataset version with `visionarch.evaluation` | artefact + `DatasetVersion` → report |

Swapping the labelling tool touches `annotation_io` only; swapping the training stack touches `trainer` and
`export_model` only.

## 4. Contracts (`visionarch_data.contracts`)
Immutable, versioned (`schema_version`, DP-9), JSON-serializable, validated at construction (DP-1).

- **`ClipManifest` entry** — the DATA_POLICY manifest row: `id`, `tier`, `source`, `license`, `license_notes`,
  `sha256`, `path` (relative to `VISIONARCH_DATA`), `media` (resolution, fps, frames), `consent`, `added`.
- **`FrameAnnotation`** (of `PoseInstance`s) — one frame of one clip: `clip_id`, `frame` (index), `skeleton`, per instance `box`,
  `points (K, 2)`, `visibility (K,)` in COCO semantics (0 unlabelled, 1 labelled occluded, 2 visible), and
  `provenance` (`teacher:<model_id>` or `human:<annotator>`, timestamp).
- **`AnnotationSet`** — frame annotations from one source and run, with the config hash that produced them.
- **`ReviewItem` / `ReviewQueue`** — frame reference, priority score, and the reasons (verdict rule ids,
  uncertainty) — so the human sees *why* a frame was chosen.
- **`DatasetVersion`** — name, version, the manifest ids and annotation-set hashes it is built from, split
  assignment **per clip** (frames of one clip never span splits — no leakage), and the content hash of the frozen
  eval split. Rebuilding from the same inputs yields the same hash (M3 exit criterion).
- **Model artefact** — already defined: `ModelManifest` (`core/artifact.py`, ARCHITECTURE §5.12) plus an
  evaluation report produced by `evaluate`.

## 5. Data flow (M3 → M4)

```
 clips ─ingest─► manifests ─pseudo_label (teacher pipeline + guardrails)─► teacher annotations + verdicts
                                                                                  │
                                    review_select (verdicts, low scores, disagreement) ▼
              human annotations ◄─annotation_io (labelling tool)◄──────────── review queue
                     │
 curate (merge: human > teacher; per-clip splits; frozen eval) ─► DatasetVersion ─export─► COCO files
                                                                                          │
                                         trainer (training image) ◄───────────────────────┘
                                             │
                                  export_model ─► ONNX + ModelManifest ─► evaluate ─► report
                                             │
                    visionarch pipeline (config change only: models://<new model>) — M4 exit
```

The guardrails do double duty: at inference time they contain failures; in the data engine their verdicts pick the
frames most worth a human's time (ROADMAP M3).

## 6. Tool choices — proposed, for the developer to decide
| Question | Options | Recommendation | Why |
|----------|---------|----------------|-----|
| Training stack | **MMPose** (RTMPose's home); Ultralytics YOLO-pose; plain PyTorch re-implementation | **MMPose 1.x pinned in the training image** | Same model family as the deployed RTMPose (fine-tune, not replace); official ONNX export path; fragility of mmcv is contained by the pinned image. Ultralytics is AGPL-3.0, which conflicts with publishing this Apache-2.0 project |
| Labelling tool | **CVAT** (self-hosted, Docker); Label Studio | **CVAT** | Skeleton/keypoint tracks with interpolation across video frames, COCO-keypoints import/export, runs locally (tier-B data never leaves the machine) |
| Dataset versioning | **Manifest-only** (hash-pinned manifests and dataset versions in git); DVC with a remote | **Manifest-only** | Tier-B media must not be uploaded to a remote; manifests and hashes already give reproducibility; DVC adds a remote and a tool for little gain at this scale |

## 7. Consequences
- The root `pyproject.toml` gains a workspace; CI runs each package's tests; import-linter gains contracts for the
  dependency arrows above.
- `contracts`, `ingest`, `curate`, `export`, and `review_select` need no GPU and no tool choice; they can be built
  first. `pseudo_label` needs a teacher model (GPU laptop), `annotation_io` needs the labelling-tool decision,
  `trainer` needs the training-stack decision and the training image.
