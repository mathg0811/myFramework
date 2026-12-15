"""The shared encoder of D-055: 2D keypoint sequences -> per-joint features -> 3D (PyTorch).

A small spatial-temporal transformer (MotionBERT-class, without its pre-training): every frame is
18 tokens (17 joints with ``(x, y, score)`` plus the root's 2D track); blocks alternate attention
across the joints of a frame and across the frames of a joint. The encoder's per-joint features
are what metric heads read later (D-055); the 3D head turns them into perspective-normalized
root-relative joints (``lift_data``).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

JOINTS = 17


class _Block(nn.Module):
    """Pre-norm self-attention + MLP over one axis of ``(B, T, J, D)``."""

    def __init__(self, dim: int, heads: int, axis: str, dropout: float) -> None:
        super().__init__()
        self.axis = axis
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        b, t, j, d = x.shape
        seq = (
            x.reshape(b * t, j, d)
            if self.axis == "joint"
            else x.transpose(1, 2).reshape(b * j, t, d)
        )
        h = self.norm1(seq)
        seq = seq + self.attn(h, h, h, need_weights=False)[0]
        seq = seq + self.mlp(self.norm2(seq))
        if self.axis == "joint":
            return seq.reshape(b, t, j, d)
        return seq.reshape(b, j, t, d).transpose(1, 2)


class LiftEncoder(nn.Module):
    """``(x (B,T,17,3), root (B,T,2))`` -> features ``(B, T, 17, dim)``.

    Args:
        dim: Token width.
        depth: Number of (joint, frame) block pairs.
        heads: Attention heads.
        max_frames: Longest window (learned temporal positions).
        dropout: Dropout in attention and MLPs.
    """

    def __init__(
        self, dim: int = 128, depth: int = 5, heads: int = 8, max_frames: int = 243,
        dropout: float = 0.1,
    ) -> None:  # fmt: skip
        super().__init__()
        self.embed = nn.Linear(3, dim)
        self.root_embed = nn.Linear(2, dim)
        self.joint_pos = nn.Parameter(torch.zeros(1, 1, JOINTS + 1, dim))
        self.time_pos = nn.Parameter(torch.zeros(1, max_frames, 1, dim))
        nn.init.trunc_normal_(self.joint_pos, std=0.02)
        nn.init.trunc_normal_(self.time_pos, std=0.02)
        self.blocks = nn.ModuleList(
            _Block(dim, heads, axis, dropout) for _ in range(depth) for axis in ("joint", "time")
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, root: Tensor) -> Tensor:
        """Per-joint features of a window."""
        t = x.shape[1]
        tokens = torch.cat([self.embed(x), self.root_embed(root)[:, :, None]], dim=2)
        tokens = tokens + self.joint_pos + self.time_pos[:, :t]
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens[:, :, :JOINTS])


class Lifter(nn.Module):
    """Encoder + 3D head: perspective-normalized root-relative 3D joints ``(B, T, 17, 3)``."""

    def __init__(self, **encoder: int | float) -> None:
        super().__init__()
        self.encoder = LiftEncoder(**encoder)  # type: ignore[arg-type]
        dim = self.encoder.embed.out_features
        self.head = nn.Linear(dim, 3)

    def forward(self, x: Tensor, root: Tensor) -> Tensor:
        """Perspective-normalized root-relative 3D of a window."""
        return self.head(self.encoder(x, root))
