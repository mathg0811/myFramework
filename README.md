# visionarch

**A model-agnostic, low-latency edge vision inference framework.**

[Korean summary](README.ko.md)

Models are treated as replaceable commodities. This project focuses on the system around them:

- **Model-agnostic boundaries** — runtime, pre/post-processing, business logic, and I/O are separated behind Protocols.
- **Defenses against AI uncertainty** — every model output passes guardrails and fallback policies before anything acts on it.
- **Low latency on constrained hardware** — an asynchronous pipeline, measured with reproducible benchmarks.

## Start here
| | |
|---|---|
| Why and what | [Vision](docs/VISION.md) |
| Where we are | [Roadmap](docs/ROADMAP.md) |
| How it is built | [Architecture](docs/ARCHITECTURE.md) |
| What was decided | [Decisions](docs/DECISIONS.md) |
| How we work | [Workflow](docs/WORKFLOW.md) · [Engineering rules](docs/ENGINEERING.md) |
| First project | [Volleyball pose](projects/volleyball_pose/README.md) |
| Development setup | [Environment §3](docs/ENVIRONMENT.md#3-toolchain) |
| AI agents | [AGENTS.md](AGENTS.md) |

## License
[Apache-2.0](LICENSE)
