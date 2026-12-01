# visionarch

**A model-agnostic, low-latency edge vision inference framework.**

[Korean summary](README.ko.md)

Models are treated as replaceable commodities; the project is about the system around them —
see the [Vision](docs/VISION.md).

## Quick start
```bash
uv sync                                               # Python 3.11 + all dependencies (uv.lock)
uv run visionarch run configs/demo_synthetic.yaml     # synthetic frames → fake detector → guardrails → JSON lines
uv run visionarch run configs/demo_pose_synthetic.yaml  # top-down pose (detector → person guards → pose), fake models
```
The demo needs no media or model files; results land in `outputs/`. Development commands:
[Environment §3](docs/ENVIRONMENT.md#3-toolchain).

## Start here
| | |
|---|---|
| Why and what | [Vision](docs/VISION.md) |
| Where we are | [Roadmap](docs/ROADMAP.md) |
| How it is built | [Architecture](docs/ARCHITECTURE.md) |
| What was decided | [Decisions](docs/DECISIONS.md) |
| How we work | [Workflow](docs/WORKFLOW.md) · [Engineering](docs/ENGINEERING.md) |
| First project | [Volleyball pose](projects/volleyball_pose/README.md) |
| Development setup | [Environment §3](docs/ENVIRONMENT.md#3-toolchain) |
| AI agents | [AGENTS.md](AGENTS.md) |

## License
[Apache-2.0](LICENSE)
