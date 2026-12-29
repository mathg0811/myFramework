# Legacy Operational Knowledge Inventory

Result of Phase R1 discovery. Format and rules: [`docs/LEGACY_MIGRATION.md`](../docs/LEGACY_MIGRATION.md) §2.

- **Baseline commit:** `01b31fd`. Every `file:line` below refers to **that commit** (`git show 01b31fd:<path>`), before
  the Phase R0 layout move (D-058).
- **Baseline verification:** 662 passed, 2 skipped, 6 deselected; import contracts 7/7 kept.
- **Abbreviations:** `V/` = `src/visionarch/`, `D/` = `packages/visionarch-data/src/visionarch_data/`,
  `T/` = `packages/visionarch-train/src/visionarch_train/`.
- **Counts:** `keep` 20, `change` 13, `delete` 0, `unknown` 21.

| Path at `01b31fd` | Path after R0 |
| :--- | :--- |
| `V/core/`, `V/ops/` | `V/shared/core/`, `V/shared/ops/` |
| `V/runtime/`, `V/io/`, `V/telemetry/` | `V/adapters/<same name>/` |
| `V/tasks/`, `V/guardrails/`, `V/analysis/`, `V/evaluation/`, `V/pipeline/` | `V/modules/<same name>/` |
| `V/cli.py`, `V/config/`, `V/bench/`, `V/testing/` | `V/apps/<same name>` |
| `V/pipeline/build.py` | `V/apps/build.py` |
| `D/`, `T/` | unchanged |

## A. Macro Flow and Module Candidates

### A.1 End-to-end flow
```text
YAML -> load_config -> build_components -> Runner (runner.py:141-149, assembly checks)
     -> source (:233) -> Q -> predict (:265) -> Q -> guard (:284) -> Q -> analyze (:305, optional) -> Q -> sink (:346)
```
- **Top-down pose:** detection -> person guard -> crop -> pose (`V/tasks/pose/top_down.py:95-136`).
- **Offline:** `ingest -> pseudo_label -> review_select -> curate -> export -> train`.

The flow can be explained end to end, which is why Path A (in-place) was selected (D-057).

### A.2 Module candidates (7)
| Candidate | Current code | Notes |
| :--- | :--- | :--- |
| `perception` | `V/tasks` | Keeps its directory name `tasks` in R0; the final name is decided with its contract in R2 |
| `guardrails` | `V/guardrails` | Issue #74 is in progress |
| `analysis` | `V/analysis` | **First pilot.** One file read inside the module (`flight.py:126`) |
| `pipeline` | `V/pipeline` | `build.py:8-10` imported `config` upwards; `build.py` moved to `apps` in R0 |
| `evaluation` | `V/evaluation` | File read at `coco.py:41` |
| `data_engine` | `packages/visionarch-data` | Separate distribution (D-059) |
| `lifting` | `packages/visionarch-train` | Separate distribution (D-059) |

### A.3 Layer separation targets
| Layer | Code that belongs there |
| :--- | :--- |
| `adapters` | ONNX backend and model store, video / image sources, JSONL / video sinks, telemetry, benchmark system probes, data-engine media / manifests / labeller HTTP |
| `apps` | `cli`, `config`, `bench`, `pipeline/build.py`, environment-variable readers (`V/runtime/model_store.py:41,56`, `V/io/data_paths.py:19,32`, `D/cli.py:301`) |
| `shared` | `core`, `ops` |

Not separated in R0 because it needs code changes rather than file moves: the environment-variable readers and the
file reads above (frozen in `tests/architecture/baseline.json`), and the benchmark system probes
(`V/bench/system.py`, `V/bench/environment.py`, still under `apps/bench/`).

**Documentation mismatch found:** `docs/ARCHITECTURE.md` §4 listed a `tools/` directory that does not exist.

## B. `keep` — State Formally in Contracts (20)
| # | Location | Behavior | Evidence | Class | Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| K1 | `V/pipeline/runner.py:276-279,424-441` | Hold-last: reuse the last good prediction, marked `FLAGGED` with a metric | Fallback policy | `keep` | `contracts/pipeline.md` |
| K2 | `V/pipeline/runner.py:241-249` | Skip a source error; abort above the consecutive limit | FM-IN-01 | `keep` | `contracts/pipeline.md` |
| K3 | `V/pipeline/runner.py:253` | A non-increasing `obs_id` is fatal | Code contract | `keep` | `contracts/pipeline.md` |
| K4 | `V/pipeline/runner.py:305-330` | Hold one packet back and deliver the last one with `final=True` | ADR-0002 | `keep` | `contracts/pipeline.md`, `contracts/analysis.md` |
| K5 | `V/pipeline/runner.py:452-475` | One failing stage stops the whole pipeline; everything is closed and the first error is reported | Code intent | `keep` | `contracts/pipeline.md` |
| K6 | `V/pipeline/queue.py:27-29,77-134` | BLOCK / DROP policies, drops are counted, the end-of-stream marker is never dropped | D-004, D-037 | `keep` | `contracts/pipeline.md` |
| K7 | `V/guardrails/fallback.py:40-67` | Unavailable backend aborts; numerical error gives an empty result without retry; anything else is retried once | FM-RT-01, FM-RT-06 | `keep` | `contracts/guardrails.md` |
| K8 | `V/guardrails/chain.py:83-107`, `V/core/guard.py:169-189` | `REJECTED` outputs are removed; an action without a shield is refused | P2, D-028 | `keep` | `contracts/guardrails.md` |
| K9 | `V/runtime/onnxruntime_backend.py:119-130` | Refuse a silent CPU fallback; verify that an FP16 model is FP16 | FM-RT-02 | `keep` | Adapter compliance tests |
| K10 | `V/runtime/model_store.py:96-149` | Verify SHA-256 on every load; fetch into a temporary directory, then move | Integrity | `keep` | Adapter compliance tests |
| K11 | `V/core/model.py:80-81` | Block NaN / Inf model outputs | FM-RT family | `keep` | `contracts/tasks.md` (perception) |
| K12 | `V/tasks/pose/rtmpose.py:81,179` | Crop padding 1.25; a score of 0 or less means invalid | OpenMMLab | `keep` | `contracts/tasks.md` (perception) |
| K13 | `V/guardrails/rules/pose_temporal.py:106,266-333` | Maximum speed 15 body heights/s; left/right swap decision | Code comments, D-044 | `keep` | `contracts/guardrails.md` |
| K14 | `V/analysis/swing.py:108` | Wrist speed measured over at least 50 ms | #104 | `keep` | `contracts/analysis.md` |
| K15 | `V/io/sources/video_file.py:104-130` | Real-time mode skips frames that are already late | D-037 | `keep` | Adapter compliance tests |
| K16 | `V/io/data_paths.py:28-31` | Block path traversal out of the data root | Security | `keep` | Adapter compliance tests |
| K17 | `V/cli.py:272-281` | Output survives a cp949 console | D-001 | `keep` | App-level tests |
| K18 | `D/curate.py:139-188` | The evaluation set is frozen | Prevents data leakage | `keep` | Data-engine contract |
| K19 | `D/labeller.py:89` | Labels are saved atomically | Code comment | `keep` | Data-engine contract |
| K20 | `projects/volleyball_pose/configs/track_pose_cuda.yaml:24-25` | Tuned tracker values (IoU 0.1, 2 s retention, and others) | `projects/volleyball_pose/reports/tracking-s0.md`: 410 -> 148 ids | `keep` | Project config; see U15 |

## C. `change` — Candidates for R2 / R3 (13)
Recorded only. **None of these was modified in R0.** "Reproduced" means the behavior was observed during discovery.

| # | Location | Problem | Evidence | Class | Target |
| :--- | :--- | :--- | :--- | :--- | :--- |
| C1 | `V/pipeline/runner.py:397,334-338` -> `V/analysis/tracking.py:120`, `flight.py:269-270`, `swing.py:158-159` | An empty `EMIT_EMPTY` prediction reaches the analyzers and raises `KeyError`, stopping the whole run; `V/cli.py:152` does not catch it either | Reproduced with `iou_tracker` after 9 records | `change` | `contracts/pipeline.md`, `contracts/analysis.md`; needs U6 |
| C2 | `V/pipeline/runner.py:266,279` | Hold-last on the first frame, with no good result yet, returns an empty result but reports `FLAGGED` | Reproduced | `change` | `contracts/pipeline.md` |
| C3 | `V/pipeline/runner.py:276-277` | An empty `EMIT_EMPTY` result overwrites the last good prediction | Reproduced | `change` | `contracts/pipeline.md` |
| C4 | `V/pipeline/runner.py:300-301` | A held result enters the history with a new timestamp and looks like a motionless person; there is no age or count limit | Code reading | `change` | `contracts/pipeline.md`; needs U5 |
| C5 | `V/pipeline/runner.py:387-391` | `SWITCH_BACKEND` without a fallback model fails at run time instead of at assembly | DP-2 violation; reproduced | `change` | `contracts/pipeline.md` |
| C6 | `V/core/errors.py:34` | Nothing raises `InferenceTimeout`; inference has no time limit | #68 | `change` | `contracts/pipeline.md` |
| C7 | `V/cli.py` (`run`) | Metrics are discarded, so `analysis.*.rejected` and others are lost; no logger, alert, or export | Code reading | `change` | `apps` design |
| C8 | `V/analysis/swing.py:190,216`, `V/analysis/flight.py:290` | Failed computations and bad samples are skipped without a metric | DP-4 violation | `change` | `contracts/analysis.md` |
| C9 | `V/io/sources/video_file.py:98-99` | A read failure is treated as end of file, so a truncated video is not reported | Disagrees with FM-IN-01 | `change` | Adapter compliance tests |
| C10 | `V/runtime/model_store.py:185` | Downloads have no timeout and no retry | Code reading | `change` | Adapter compliance tests |
| C11 | `V/config/assemble.py:104,137` | A broad `except` silently drops type checking | Code reading | `change` | `apps` design |
| C12 | `V/guardrails/rules/pose_temporal.py:205-206`, `V/guardrails/rules/pose.py:150` | Too many warnings on normal rallies (bone length 73 % of frames, overlap about half) | `docs/reviews/2026-12-06.md:27`, #74 | `change` | `contracts/guardrails.md` |
| C13 | `T/lift_train.py:52` | The seed includes the current time, so training is not reproducible | Code reading | `change` | Training package |

## D. `delete`
No confirmed candidates.

## E. `unknown` — Waiting for a Human Answer (21)
**Never delete or change any of these unilaterally.** U13–U15 (with U6) come first: they block the `analysis` pilot
contract. The "Answer" column is filled in only from the developer's reply.

### E.1 Execution and recovery
| # | Question | Location | Class | Answer |
| :--- | :--- | :--- | :--- | :--- |
| U1 | What are the limits of 5 inference attempts and 10 consecutive source errors based on? | `V/pipeline/runner.py:54`, `:77` | `unknown` | — |
| U2 | Are the 30 s thread-join timeout, the 0.1 s runner poll, and the 0.05 s queue poll measured values? | `V/pipeline/runner.py:57,59`, `V/pipeline/queue.py` | `unknown` | — |
| U3 | Why are the queue size and the history size both 8? | `V/config/schema.py` | `unknown` | — |
| U4 | Why is retry tracking limited to 256 observations? | `V/guardrails/fallback.py:16` | `unknown` | — |
| U5 | How long may hold-last last in live operation (ms or frames)? | `V/pipeline/runner.py` | `unknown` | — |
| U6 | On `EMIT_EMPTY`, should analyzers be skipped or receive an explicit "no observation"? | `V/pipeline/runner.py` | `unknown` | — |

### E.2 Guardrails
| # | Question | Location | Class | Answer |
| :--- | :--- | :--- | :--- | :--- |
| U7 | Where do the `geometry_sanity` values come from (minimum size 2, aspect ratio 8, duplicate IoU 0.9)? | `V/guardrails/rules/basic.py:115-117` | `unknown` | — |
| U8 | Which person limit is authoritative? Code: `count_cap` 100 and `person_cap` 10; configs: 50 and 14; D-045 target: at most 10 persons | `V/guardrails/rules/pose.py:36`, `configs/` | `unknown` | — |
| U9 | What is the minimum person height of 48 based on? | `V/guardrails/rules/pose.py:73` | `unknown` | — |
| U10 | Is the difference between the 0.3 confidence thresholds and YOLOX's 0.25 intended? | `V/guardrails/rules/basic.py:27`, `V/guardrails/rules/pose.py:104`, `V/analysis/swing.py:114`, `V/io/sinks/video.py:50`; `V/tasks/detection/yolox.py:75` | `unknown` | — |
| U11 | Are NMS 0.45 and at most 100 detections the defaults of the original model? | `V/tasks/detection/yolox.py` | `unknown` | — |
| U12 | Where do the temporal-rule values come from (maximum gap 0.25 s, minimum IoU 0.3, left/right swap ratio 0.5, minimum offset 0.05, minimum bone length 0.05)? | `V/guardrails/rules/pose_temporal.py` | `unknown` | — |

### E.3 Analysis (answer first — `analysis` pilot)
| # | Question | Location | Class | Answer |
| :--- | :--- | :--- | :--- | :--- |
| U13 | Where do the flight values come from (take-off 0.06, contact 0.02, stop ratio 0.3, confirmation 2 frames, flight 0.2–1.2 s, gap 0.1 s, coverage 0.6, ground window 0.3 s)? | `V/analysis/flight.py` | `unknown` | — |
| U14 | Where do the swing values come from (minimum speed 3.0 m/s, at least 3 samples, gap 0.1 s, floor window 0.3 s)? | `V/analysis/swing.py` | `unknown` | — |
| U15 | Should the tracker defaults be the volleyball-tuned values or general-purpose values? | `V/analysis/tracking.py:74-79` | `unknown` | — |

### E.4 I/O, data, and training
| # | Question | Location | Class | Answer |
| :--- | :--- | :--- | :--- | :--- |
| U16 | Is assuming 30 FPS acceptable when the rate is unknown? It can distort speed and flight time | `V/io/sources/video_file.py:62,69` | `unknown` | — |
| U17 | Is it intended that video output runs at 25 FPS regardless of the source? | `V/io/sinks/video.py` | `unknown` | — |
| U18 | What are the review-selection values based on (budget 200, 50 per clip, gap 5, priority 0.3, and the level weights)? | `D/review_select.py` | `unknown` | — |
| U19 | What are the 0.2 evaluation / 0.1 validation split and the 2.0 px click error based on? | `D/curate.py`, `D/calibrate.py` | `unknown` | — |
| U20 | Are the training noise and the loss weights (velocity 2.0, bone 0.5) experimental results? | `T/lift_train.py` | `unknown` | — |
| U21 | What is the 200 ms GPU polling interval based on? | `V/bench/system.py` | `unknown` | — |
