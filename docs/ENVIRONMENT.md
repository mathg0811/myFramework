# Environment

Hardware and environments used to develop, train, test, and benchmark. Decisions behind them: D-001, D-008, D-010, D-018.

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
| GPU CI | Self-hosted runner on the reference laptop | Manual trigger or `gpu-test` label only |

## 3. Toolchain
- Python 3.11, managed with `uv`; `uv.lock` is committed.
- Dependency extras: `cpu`, `gpu`, `dev` (defined in `pyproject.toml`, issue #3).

## 4. Operating Rules
1. **Datasets live on the Linux filesystem** (WSL2 ext4 or a Docker volume), never under `/mnt/c` — cross-filesystem I/O is many times slower.
2. **Do not install an NVIDIA driver inside WSL2**; the Windows driver is shared automatically.
3. **One GPU job at a time**: training, GPU CI, and benchmarks never run concurrently on the 6 GB GPU.
4. **Benchmark hygiene**: on AC power, background GPU applications closed (launchers, games, browsers with GPU acceleration),
   and the power state, clocks, driver, and runtime versions recorded with every result.
