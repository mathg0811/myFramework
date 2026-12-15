# visionarch-train

Training for visionarch models ([ADR-0001](../../docs/adr/0001-data-engine-and-training.md)). It may import
`visionarch` and `visionarch_data.contracts`; inference never imports it (P6).

- `lift_data`: windows of 2D keypoint sequences and their 3D joints, perspective normalization, input noise (numpy).
- `lift_model`, `lift_train`: the shared 3D encoder of D-055 (PyTorch, runs in the training image).

Run in the training image: see `docs/ENVIRONMENT.md` §3.
