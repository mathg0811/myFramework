# Shapes Demo
An example project on synthetic video that anyone may use. It runs every flow of the framework with real libraries: PyTorch
training, ONNX export, conversion, evaluation, video analysis, an ensemble in real time, HTTP, and a closed loop.

**What it proves:** the parts fit together and the numbers are measured. **What it does not prove:** accuracy on real
scenes. Coloured shapes are easy, and the "robot" is a simulated point that reaches every command within one frame.

## Results
Measured on 4 virtual CPU cores without a GPU. Conditions and code version: [`reports/`](reports/).

### Building a model
400 videos, split by video; five labelled frames each. One network with two heads: boxes of three shapes, and
bright or dark. Limits: AP50 at least 0.90, light accuracy at least 0.95, every frame predicted.

| Model | Precision | File | AP | AP50 | Light | Latency p50 / p99 |
|-------|-----------|------|----|------|-------|-------------------|
| `shapes` | FP32 | 783 kB | 0.754 | 0.949 | 1.000 | 2.6 / 3.7 ms |
| `shapes` | FP16 (candidate) | 419 kB | 0.753 | 0.949 | 1.000 | 2.7 / 3.7 ms |
| `shapes` | INT8 | 259 kB | 0.733 | 0.945 | 1.000 | 2.4 / 3.1 ms |
| `shapes_b` | FP16 (candidate) | 261 kB | 0.759 | 0.954 | 1.000 | — |
| Ensemble of both | FP16 | — | — | — | — | 6.4 / 7.4 ms |

FP16 makes the file smaller but not faster on a CPU. The FP32 and INT8 rows start from the same trained weights.
Their configurations
are not in the repository. The accuracy reports of FP16 and INT8 were made again with commit `df9179b`; the code version
inside them is that of the training.

- The candidates wait for a person's approval. None was released.
- **The gate works:** the first model, trained on 48 videos, reached AP50 0.853 and was rejected. More data
  fixed it; the accuracy limits stayed.
- **The comparison with the unconverted model tells the precisions apart.** Boxes are matched by overlap, on all 5,550 test
  frames. The limits were set after measuring FP16, so for FP16 they only guard against later changes.

  | Model | Boxes without a counterpart (limit 0.1 %) | Largest score difference (limit 0.02) | Result |
  |-------|------|------|--------|
  | `shapes` FP16 | 0.01 % | 0.004 | accepted |
  | `shapes_b` FP16 | none | 0.004 | accepted |
  | `shapes` INT8 | 2.08 % | 0.27 | rejected, although its AP50 is within the limit |
- With equal seeds, a second run from nothing gave the same losses and metrics on the same machine.

### Running it
Videos of 150 frames that were not part of the dataset, from different seeds.

| Flow | Steps with a fresh result | Time per step p50 / p99 | Compared with the truth |
|------|---------------------------|-------------------------|-------------------------|
| Video analysis | 150 of 150 | 2.9 / 4.0 ms | One shape: right count in 149 frames, one box too many in 1 frame, 2 tracks |
| Ensemble at 25 frames/s, limit 40 ms | 150 of 150, no missed deadline | 8.0 / 11.9 ms | Two shapes: right count in 142 frames, boxes too many in 8 frames, 4 tracks |

- Both models or the merging leave some extra boxes, so there are more tracks than shapes.
- **Two models disturbed each other:** waiting threads of ONNX Runtime took the processor from the other model. Without
  them the ensemble's p99 fell from 22 to 11 ms in the first comparison.
- HTTP: two images in a row kept their track; a request without an image got status 422.
  With 64 sources open, further ones got 503 until one was closed.

### Closed loop
A pointer follows a moving circle that it sees through the trained model. From frame 120 to 134 the lens is covered.

| | Without a rule | With `UsableImage` |
|---|---|---|
| Commands sent while the lens is covered | 15 of 15 steps | 0 of 15 steps |
| Distance to the target after 2 s, median | 4.3 mm | 4.0 mm |
| Distance to the target after 2 s, 95th percentile | 162 mm | 27 mm |
| Largest speed (limit 0.5 m/s) | 0.5 m/s | 0.5 m/s |

- **A model answers on a black image.** Without a rule it reported 13 shapes in every covered frame, with scores up to 0.60, and
  the pointer left its target for them. The shield did not help: each command was within range and speed.
- The project rule `UsableImage` rejects images without contrast. With it, no command is sent while the lens is covered.
- The other steps without a command are frames in which a square hides the circle; the policy then proposes nothing.

## Repeat it
From the repository root, with the extras `cpu`, `video`, `convert`, `train`, `evaluate`, and `serve`, and
`PYTHONPATH=projects/shapes_demo/src`:

```bash
python -m shapes_demo.generate runs/shapes/raw
python -m shapes_demo.generate runs/shapes/unseen --videos 3 --frames 150 --first-seed 10000
visionarch-next ingest runs/shapes/raw/ingest.yaml
visionarch-next build projects/shapes_demo/configs/build.yaml
visionarch-next build projects/shapes_demo/configs/build_b.yaml
visionarch-next run projects/shapes_demo/configs/video.yaml
visionarch-next run projects/shapes_demo/configs/ensemble.yaml
visionarch-next run projects/shapes_demo/configs/reach.yaml
python -m shapes_demo.judge_reach runs/shapes/out/reach.jsonl
visionarch-next serve projects/shapes_demo/configs/serve.yaml
```

`visionarch-next build approve <config>` releases a model as `shapes@1`. Only a person runs it.

## Contents
| Path | Content |
|------|---------|
| `configs/` | One file per flow |
| `src/shapes_demo/scenes.py`, `generate.py` | Drawing with exact ground truth; dataset |
| `src/shapes_demo/reach.py` | Simulator, world model, policy |
| `src/shapes_demo/rules.py` | Safety rule of this project |
| `src/shapes_demo/judge_reach.py` | Compares a stored run with the simulated truth |
