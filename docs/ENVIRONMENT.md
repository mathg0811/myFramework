# Environment

Owner of: reference hardware, where development, training, inference, and CI run, toolchain commands, and
operating rules for the GPU machine. Decisions behind them: D-001, D-008, D-010, D-018.

## 1. Reference Hardware
| Item | Value | Implication |
|------|-------|-------------|
| GPU | NVIDIA GeForce RTX 4050 Laptop, **6 GB VRAM**, **44 W power cap** | Low-TGP variant: sustained clocks are power/thermal limited |
| Driver | 595.79, WDDM, supports CUDA ≤ 13.2 | CUDA 12.x / 13.x user-space runtimes both work (driver is backward compatible). WDDM adds launch overhead compared with Linux — measured as part of the real Windows deployment cost |
| Class | Memory budget comparable to a Jetson Orin Nano (8 GB shared) | Every deployment target must fit in ≤ 6 GB VRAM |

## 2. Environments
| Role | Where | Notes |
|------|-------|-------|
| Inference and benchmarks | **Native Windows** | Matches the deployment target |
| Training | **Docker image on the WSL2 backend**, GPU enabled | The training stack is version-fragile, so it is pinned in an image; the same image runs in the cloud |
| Development shell | WSL2 (e.g. VS Code Remote) | Builds and runs the training image |
| CPU CI | GitHub-hosted `ubuntu-latest` and `windows-latest` | Every PR |
| GPU CI | Self-hosted runner on the reference laptop (`.github/workflows/gpu.yml`) | Manual trigger or `gpu-test` label only; setup in §2.1 |

### 2.1 GPU runner setup (Windows laptop)
One-time, about 10 minutes. Prerequisites: NVIDIA driver (CUDA ≥ 12 support) and Git. CUDA and cuDNN come from pip
through the `gpu` extra and are loaded explicitly by the backend (ER-4) — no separate CUDA installation is needed.

1. GitHub → repository **Settings → Actions → Runners → New self-hosted runner** → Windows, x64. Run the shown
   download and `config.cmd` commands in PowerShell in a folder such as `C:\actions-runner`.
2. When `config.cmd` asks for additional labels, enter **`gpu`** (`self-hosted`, `Windows`, `X64` are automatic).
3. Start it **interactively** with `run.cmd` when you want GPU jobs, and stop it (Ctrl+C) before training — one GPU
   job at a time (§5). Running it as a Windows service is possible but keeps the GPU shared with everything else.
4. **Settings → Actions → General → Fork pull request workflows**: require approval for all outside collaborators.
   The workflow also refuses pull requests from forks; revisit when collaborators join (D-008).
5. Run: **Actions → GPU → Run workflow** (optionally with a benchmark config), or add the **`gpu-test`** label to a PR.
   Benchmarks read their clip through `data://` from `VISIONARCH_DATA` — set it in the shell that starts `run.cmd`
   (the checkout is cleaned on every job); the report is uploaded as the `benchmark-report` artifact.

## 3. Toolchain
- Python 3.11 (`.python-version`), managed with `uv`; `uv.lock` is committed and CI installs with `--locked`.
- Runtime extras: `cpu` (onnxruntime) or `gpu` (onnxruntime-gpu with CUDA / cuDNN from pip) — mutually exclusive,
  declared as a uv conflict;
  `video` (opencv-python-headless) for video-file sources; `convert` (onnx, onnxconverter-common) to build derived
  FP16 models. The dev group includes OpenCV so CI can test video I/O.
- Development tools (ruff, mypy, pytest, import-linter, onnx for generated test models) are the `dev` dependency group,
  installed by default. CI installs `--extra cpu` so the ONNX Runtime backend is tested on every PR.

```bash
uv sync                 # framework + dev tools
uv sync --extra cpu     # + CPU inference runtime
uv sync --extra gpu     # + CUDA inference runtime (Windows / Linux with an NVIDIA GPU)

uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run lint-imports
uv run python -m tests.architecture                                          # architecture gates
uv run python -m tests.architecture.check_merge_policy --base origin/dev     # after committing
uv run pytest           # CPU tests (needs `--extra cpu`); `uv run pytest -m "gpu or model"` on a GPU machine
uv run python -m tests.architecture.ci_pytest tests/unit/ -m unit            # one layer, zero skips

uv run visionarch bench run <config> --label <name>      # JSON + Markdown report in outputs/bench/
uv run visionarch bench compare <a.json> <b.json> ...    # side-by-side Markdown table
uv run visionarch bench failures <config>               # guardrail detection / false-alarm rates (synthetic)
uv run visionarch eval compare <ref.jsonl> <cand.jsonl>  # agreement of two runs (FP16 vs FP32, model A vs B)
uv run visionarch eval coco <config> <person_keypoints_eval.json>  # accuracy (OKS AP, PCK) on a COCO keypoints set

# data engine (packages/visionarch-data, installed with the dev group); media under $VISIONARCH_DATA
uv run visionarch-data ingest --manifest projects/volleyball_pose/data/manifests/clips.yaml \
  --project volleyball_pose --tier A --source self-recorded --license CC-BY-4.0 --consent yes \
  --prefix volley-a "$VISIONARCH_DATA"/volleyball_pose/A/self/*.mp4
uv run visionarch-data verify --manifest projects/volleyball_pose/data/manifests/clips.yaml
uv run visionarch-data pseudo-label --config <teacher pipeline.yaml> --manifest <clips.yaml> --name teacher-1 \
  --out "$VISIONARCH_DATA"/.../teacher-1.json --signals "$VISIONARCH_DATA"/.../teacher-1.signals.json
uv run visionarch-data review-select --signals <signals.json> --name review-1 --out <queue.json> --budget 200
uv run visionarch-data curate --manifest <clips.yaml> --annotations <human.json> <teacher.json> \
  --name volleyball-pose --version 1 --eval-clips <id>,<id> \
  --out projects/volleyball_pose/data/datasets/volleyball-pose-1.yaml --merged "$VISIONARCH_DATA"/.../merged-1.json
uv run visionarch-data export --dataset <dataset.yaml> --manifest <clips.yaml> --merged <merged.json> \
  --out "$VISIONARCH_DATA"/volleyball_pose/exports/volleyball-pose-1   # COCO keypoints + frames
```

### 3.1 Training image (D-018)
`docker/train.Dockerfile` pins the training stack (PyTorch with CUDA); `packages/visionarch-train` declares no PyTorch
dependency, so the lock and CI never pull it. The repository is mounted at `/work` and the data root at `/data`
(read-only) at run time — nothing is copied into the image, so tier-B data never enters an image layer.

```bash
docker build -t visionarch-train:dev -f docker/train.Dockerfile docker
docker run --rm --gpus all --shm-size=2g -v "$PWD:/work" -v "$VISIONARCH_DATA:/data:ro" visionarch-train:dev \
  python -m visionarch_train.lift_train train --data /data/derived/sportspose_lift --out /work/outputs/train/lift
```

The lifting data (a few hundred MB, held in memory) is built on the host by
`projects/volleyball_pose/scripts/build_sportspose_lift.py`; small in-memory sets may stay on the Windows data root,
large image datasets follow §5 rule 1. Docker Desktop not starting after an unclean shutdown:
[troubleshooting/2026-12-16-docker-desktop-stale-socket.md](troubleshooting/2026-12-16-docker-desktop-stale-socket.md).

## 4. Model Store
Model files never go into git (`ARCHITECTURE.md` §5.12). They live in `VISIONARCH_MODELS`
(default `~/.cache/visionarch/models`; on Windows `%USERPROFILE%\.cache\visionarch\models`).

```bash
uv run visionarch models list                         # known models, fetched or missing, license
uv run visionarch models fetch yolox-s rtmpose-m      # download + verify (idempotent; --force to re-download)
uv run visionarch models path yolox-s                 # verified path of a fetched model
uv run visionarch models fetch yolox-s-fp16           # derived: fetches yolox-s, converts locally (`--extra convert`)
```
The cloud agent sandbox can reach GitHub releases (YOLOX) but not `download.openmmlab.com` (RTMPose): fetch
RTMPose on the developer machine. Its first fetch records the SHA-256 to pin in `runtime/manifests/rtmpose-m.json`.

## 5. Operating Rules
1. **Datasets live on the Linux filesystem** (WSL2 ext4 or a Docker volume), never under `/mnt/c` — cross-filesystem I/O is many times slower.
2. **Do not install an NVIDIA driver inside WSL2**; the Windows driver is shared automatically.
3. **One GPU job at a time**: training, GPU CI, and benchmarks never run concurrently on the 6 GB GPU.
4. **Benchmark hygiene**: on AC power, background GPU applications closed (launchers, games, browsers with GPU acceleration),
   and the power state, clocks, driver, and runtime versions recorded with every result — `visionarch bench` captures
   them in the report automatically; a report with `power_source: battery` or a dirty tree is not committed.
