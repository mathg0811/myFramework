# Vision

Owner of: why the project exists, its philosophy, what the portfolio must demonstrate, and the
framework-vs-project concept. Agents start at [`AGENTS.md`](../AGENTS.md).

## In one sentence
A model-agnostic, low-latency edge vision inference framework. Models are replaceable commodities;
the real deliverables are **system architecture, interface contracts, defenses against AI uncertainty, and hardware optimization**.

## North star
A **general-purpose perception → reasoning → action framework** that can grow into
robotics (3D perception and VLA action decisions) and multimodal video understanding (e.g. sports analysis)
without rewriting its core. Only one target is implemented at a time, but every change must respect this
extensibility. The principles that make this possible are in [`ARCHITECTURE.md` §1](ARCHITECTURE.md#1-extensibility-principles).

## Philosophy
- **Models are cogs.** CNNs, ViTs, VLMs, and VLAs come and go; the boundaries between runtime, pre/post-processing,
  business logic, and I/O stay fixed.
- **Never trust model output.** Probabilistic outputs are checked against physics, domain rules, and confidence
  guardrails before anything acts on them. *The model proposes, the system disposes.*
- **Engineered under constraints.** Memory and latency budgets of edge hardware are design inputs, not afterthoughts.
- **Operated like production.** Issues, branches, reviews, CI, incidents, and fixes are recorded as they happen.

This philosophy is made concrete by the structural principles P1–P6 ([`ARCHITECTURE.md` §1](ARCHITECTURE.md#1-extensibility-principles))
and the design principles DP-1 – DP-9 ([`ENGINEERING.md` §1](ENGINEERING.md#1-design-principles)).

## What the portfolio must demonstrate
1. **Separation** — how the pipeline is decomposed and how modules run independently
2. **Performance** — measured, reproducible latency/throughput results (benchmarks, not claims)
3. **Safety nets** — how the system detects and contains AI failures, demonstrated with failure-injection benchmarks
4. **Structural uncertainty handling** — the architecture itself, not individual models, makes uncertainty manageable

## Framework and projects
`visionarch` is a **framework**; concrete work happens in **projects** built on top of it.
- A project is assembled from configuration: components are chosen by registry name from typed, validated configs.
  The framework contains no project-specific code.
- A project owns its configs, data manifests, training recipes, evaluation reports, and benchmarks under `projects/<name>/`.
- Active project: [`projects/volleyball_pose`](../projects/volleyball_pose/README.md).
