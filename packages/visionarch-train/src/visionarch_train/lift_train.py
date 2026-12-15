"""Train and evaluate the shared 3D encoder (D-055, #106) in the training image.

Usage (inside the image, repository mounted at /work):
    python -m visionarch_train.lift_train train --data /data/derived/sportspose_lift \
        --out /work/outputs/train/lift
    python -m visionarch_train.lift_train evaluate --data ... --checkpoint .../best.pt

Training windows mix the pose model's keypoints (where cached) with corrupted exact projections,
at strides 1-3 (90 / 45 / 30 fps). Losses on the perspective-normalized targets (``lift_data``):
joint position, joint velocity (the swing speed depends on it), and bone-length constancy in
metres. Evaluation reports MPJPE in metres (root-relative, with the true root depth) per input
source, and the peak wrist speed of overhand swings (``volley`` records) against 3D.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from visionarch_train.lift_data import LiftSplit, Noise, sample, window_starts
from visionarch_train.lift_model import Lifter

BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 6), (11, 12),
         (5, 11), (6, 12)]  # fmt: skip
LENGTH = 81


class _Windows(Dataset[tuple[Tensor, ...]]):
    def __init__(self, split: LiftSplit, length: int, seed: int) -> None:
        self.split = split
        self.length = length
        # Windows leave room for stride 3 and start every 27 frames; the random offset and stride
        # in __getitem__ cover the frames in between over the epochs.
        self.starts = window_starts(split, length * 3, step=27)
        self.rtm = np.array([split.has_rtm(r) for r in range(len(split))])
        self.noise = Noise()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> tuple[Tensor, ...]:
        rng = np.random.default_rng((self.seed, i, int(time.time_ns() % 1_000_003)))
        record, start = (int(v) for v in self.starts[i])
        stride = int(rng.integers(1, 4))
        start += int(rng.integers(0, (3 - stride) * (self.length - 1) + 1))
        source = "rtm" if self.rtm[record] and rng.random() < 0.5 else "exact"
        try:
            x, root, y, scale, _ = sample(
                self.split, record, start, self.length, stride, source=source,
                noise=self.noise, rng=rng,
            )  # fmt: skip
        except ValueError:  # the pose model lost the torso in the whole window
            x, root, y, scale, _ = sample(
                self.split, record, start, self.length, stride, source="exact",
                noise=self.noise, rng=rng,
            )  # fmt: skip
        if rng.random() < 0.5:  # horizontal flip: mirror x and swap left / right
            x, root, y = _flip(x, root, y)
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (x, root, y, scale))


_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def _flip(x: np.ndarray, root: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    x, root, y = x[:, _SWAP].copy(), root.copy(), y[:, _SWAP].copy()
    x[..., 0] *= -1
    root[..., 0] *= -1
    y[..., 0] *= -1
    return x, root, y


def losses(pred: Tensor, y: Tensor, scale: Tensor) -> dict[str, Tensor]:
    """Position, velocity, and bone-length terms (normalized units; bones in metres)."""
    pos = (pred - y).norm(dim=-1).mean()
    vel = ((pred[:, 1:] - pred[:, :-1]) - (y[:, 1:] - y[:, :-1])).norm(dim=-1).mean()
    metres = pred * scale[:, :, None, None]
    a, b = zip(*BONES, strict=True)
    bones = (metres[:, :, list(a)] - metres[:, :, list(b)]).norm(dim=-1)
    bone = bones.std(dim=1).mean()
    return {"pos": pos, "vel": vel, "bone": bone, "total": pos + 2.0 * vel + 0.5 * bone}


def train(args: argparse.Namespace) -> None:
    """Train, keeping the checkpoint with the best validation MPJPE."""
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = _Windows(LiftSplit.load(args.data / "train.npz"), LENGTH, args.seed)
    val_split = LiftSplit.load(args.data / "val.npz")
    loader = DataLoader(
        train_set, batch_size=args.batch, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0,
    )  # fmt: skip
    model = Lifter().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * len(loader)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=steps, pct_start=0.05
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    log: list[dict[str, Any]] = []
    for epoch in range(args.epochs):
        model.train()
        started, totals = time.time(), {"pos": 0.0, "vel": 0.0, "bone": 0.0, "total": 0.0}
        for x, root, y, scale in loader:
            x, root, y, scale = (a.to(device, non_blocking=True) for a in (x, root, y, scale))
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                pred = model(x, root)
            parts = losses(pred.float(), y, scale)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(parts["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            for k in totals:
                totals[k] += float(parts[k]) / len(loader)
        val = evaluate_split(model, val_split, device, swings=False)
        entry = {"epoch": epoch, "seconds": round(time.time() - started), **totals, **val}
        log.append(entry)
        print(json.dumps(entry), flush=True)
        state = {"model": model.state_dict(), "epoch": epoch, "val": val}
        torch.save(state, args.out / "last.pt")
        if val["mpjpe_rtm_mm"] < best:
            best = val["mpjpe_rtm_mm"]
            torch.save(state, args.out / "best.pt")
    (args.out / "log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


@torch.no_grad()
def predict_record(
    model: Lifter, split: LiftSplit, record: int, source: str, device: torch.device
) -> tuple[np.ndarray, np.ndarray] | None:
    """Whole-record 3D in metres (root-relative, true root depth) by windows; with the truth."""
    model.eval()
    n = int(split.offsets[record + 1] - split.offsets[record])
    if n < LENGTH:
        return None
    starts = [*range(0, n - LENGTH + 1, LENGTH // 3), n - LENGTH]
    total = np.zeros((n, 17, 3))
    weight = np.zeros(n)
    truth = np.zeros((n, 17, 3))
    for s in sorted(set(starts)):
        try:
            x, root, y, scale, _ = sample(split, record, s, LENGTH, 1, source=source)
        except ValueError:
            continue
        pred = model(torch.from_numpy(x)[None].to(device), torch.from_numpy(root)[None].to(device))
        metres = pred[0].float().cpu().numpy() * scale[:, None, None]
        w = np.hanning(LENGTH + 2)[1:-1]
        total[s : s + LENGTH] += metres * w[:, None, None]
        weight[s : s + LENGTH] += w
        truth[s : s + LENGTH] = y * scale[:, None, None]
    if not (weight > 0).all():
        return None
    return total / weight[:, None, None], truth


def peak_speed(joints: np.ndarray, t: np.ndarray, span_s: float = 0.05) -> float:
    """Peak wrist speed of overhand motion (wrist above its shoulder in the image's y), m/s."""
    m = max(1, int(np.ceil(span_s / float(np.median(np.diff(t))) - 1e-9)))
    best = 0.0
    for shoulder, wrist in ((5, 9), (6, 10)):
        p = joints[:, wrist]
        v = np.linalg.norm(p[m:] - p[:-m], axis=1) / (t[m:] - t[:-m])
        above = joints[m:, wrist, 1] < joints[m:, shoulder, 1]
        if above.any():
            best = max(best, float(v[above].max()))
    return best


def evaluate_split(
    model: Lifter,
    split: LiftSplit,
    device: torch.device,
    *,
    swings: bool,
    motions: list[str] | None = None,
) -> dict[str, float]:
    """MPJPE per source (mm) and, with ``swings``, peak wrist speed errors (%)."""
    errors: dict[str, list[float]] = {"exact": [], "rtm": []}
    speed: list[float] = []
    for r in range(len(split)):
        lo, hi = int(split.offsets[r]), int(split.offsets[r + 1])
        for source in ("exact", "rtm"):
            if source == "rtm" and not split.has_rtm(r):
                continue
            out = predict_record(model, split, r, source, device)
            if out is None:
                continue
            pred, truth = out
            errors[source].append(float(np.linalg.norm(pred - truth, axis=-1).mean()))
            if swings and source == "rtm" and (motions is None or motions[r] == "volley"):
                t = split.t[lo:hi].astype(np.float64)
                root = split.j3d[lo:hi][:, [11, 12]].mean(axis=1)[:, None]
                true_speed = peak_speed(split.j3d[lo:hi].astype(np.float64), t)
                if true_speed >= 3.0:
                    speed.append(peak_speed(pred + root, t) / true_speed - 1)
    result = {
        f"mpjpe_{k}_mm": 1000 * float(np.mean(v)) if v else math.nan for k, v in errors.items()
    }
    if swings and speed:
        s = 100 * np.asarray(speed)
        result |= {
            "swings": float(len(s)),
            "speed_bias_pct": float(np.median(s)),
            "speed_p50_pct": float(np.median(np.abs(s))),
            "speed_p90_pct": float(np.percentile(np.abs(s), 90)),
        }
    return result


def evaluate(args: argparse.Namespace) -> None:
    """Evaluate a checkpoint on the test and outdoor splits."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Lifter().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    report: dict[str, Any] = {}
    for name in args.splits:
        split = LiftSplit.load(args.data / f"{name}.npz")
        meta = json.loads((args.data / f"{name}.meta.json").read_text(encoding="utf-8"))
        report[name] = evaluate_split(
            model, split, device, swings=True, motions=[m["motion"] for m in meta]
        )
        print(name, json.dumps(report[name]), flush=True)
    out = args.checkpoint.with_suffix(".eval.json")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch", type=int, default=32)  # 64 fills 5.1 of 6 GB
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--splits", nargs="*", default=["test", "outdoor"])
    args = parser.parse_args()
    train(args) if args.command == "train" else evaluate(args)


if __name__ == "__main__":
    main()
