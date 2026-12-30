"""Networks built from a ModelSpec: one backbone, any number of named heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from visionarch.shared.errors import DependencyUnavailableError, InvalidInputError
from visionarch.shared.types import HeadSpec, ModelSpec, StreamKind

STRIDE = 8
RESNET_DEPTHS = (18, 34, 50, 101, 152)


def _block(inputs: int, outputs: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


def _tiny_conv(width: int = 32) -> tuple[nn.Module, int]:
    """Three halvings, seven convolutions; trains on a CPU."""
    layers = [
        _block(3, width // 2, 2),
        _block(width // 2, width, 2),
        _block(width, width, 1),
        _block(width, width * 2, 2),
        _block(width * 2, width * 2, 1),
        _block(width * 2, width * 2, 1),
        _block(width * 2, width * 2, 1),
    ]
    return nn.Sequential(*layers), width * 2


def _torchvision_resnet(depth: int = 18) -> tuple[nn.Module, int]:
    """The first stages of a torchvision ResNet, up to stride 8."""
    if depth not in RESNET_DEPTHS:
        raise InvalidInputError(f"no ResNet of depth {depth}: {list(RESNET_DEPTHS)}")
    try:
        import torchvision
    except ModuleNotFoundError as error:
        raise DependencyUnavailableError("this backbone needs torchvision") from error
    net = getattr(torchvision.models, f"resnet{depth}")(weights=None)
    stages = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2]
    return nn.Sequential(*stages), net.layer2[-1].bn2.num_features if depth < 50 else 512


BACKBONES = {"tiny_conv": _tiny_conv, "torchvision_resnet": _torchvision_resnet}


class BoxesHead(nn.Module):
    """One box per grid cell, returned as x1, y1, x2, y2 in model pixels, then class scores."""

    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        self.stem = _block(channels, channels, 1)
        self.out = nn.Conv2d(channels, 4 + classes, 1)
        nn.init.constant_(self.out.bias[4:], -4.0)  # most cells are empty

    def raw(self, features: Tensor) -> Tensor:
        """B x (4 + C) x H x W: centre offset, log size, class logits."""
        result: Tensor = self.out(self.stem(features))
        return result

    def forward(self, features: Tensor) -> Tensor:
        """B x (H * W) x (4 + C)."""
        raw = self.raw(features)
        rows, columns = features.shape[2], features.shape[3]
        y, x = torch.meshgrid(
            torch.arange(rows, dtype=raw.dtype, device=raw.device),
            torch.arange(columns, dtype=raw.dtype, device=raw.device),
            indexing="ij",
        )
        centre = (torch.stack([x, y]) + 0.5 + raw[:, :2]) * STRIDE
        half = torch.exp(raw[:, 2:4].clamp(-4, 6)) * STRIDE / 2
        boxes = torch.cat([centre - half, centre + half, raw[:, 4:].sigmoid()], dim=1)
        return boxes.flatten(2).transpose(1, 2)


class PooledHead(nn.Module):
    """One vector per image; class scores or free values."""

    def __init__(self, channels: int, size: int, scores: bool) -> None:
        super().__init__()
        self.out = nn.Linear(channels, size)
        self.scores = scores

    def raw(self, features: Tensor) -> Tensor:
        """B x size, before the sigmoid."""
        result: Tensor = self.out(features.mean(dim=(2, 3)))
        return result

    def forward(self, features: Tensor) -> Tensor:
        """B x size."""
        raw = self.raw(features)
        return raw.sigmoid() if self.scores else raw


class Network(nn.Module):
    """Images (B x 3 x H x W, RGB, 0-1) to one tensor per head, in the order of the definition."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        build = BACKBONES.get(spec.backbone)
        if build is None:
            raise InvalidInputError(f"unknown backbone {spec.backbone!r}: {sorted(BACKBONES)}")
        self.names = tuple(head.name for head in spec.heads)
        options = dict(spec.params.get("backbone", {}))
        try:
            self.backbone, channels = build(**options)
        except TypeError as error:
            raise InvalidInputError(f"{spec.backbone}: {error}") from error
        self.heads = nn.ModuleDict({head.name: _head(head, channels) for head in spec.heads})

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        """One tensor per head."""
        features = self.backbone(images)
        return tuple(self.heads[name](features) for name in self.names)


def _head(spec: HeadSpec, channels: int) -> nn.Module:
    if spec.kind == "boxes" and spec.labels:
        return BoxesHead(channels, len(spec.labels))
    if spec.kind == "classes" and spec.labels:
        return PooledHead(channels, len(spec.labels), scores=True)
    if spec.kind == "vector" and "size" in spec.params:
        return PooledHead(channels, int(spec.params["size"]), scores=False)
    raise InvalidInputError(
        f"head {spec.name!r}: trainable are 'boxes' and 'classes' with labels, and 'vector' with a "
        "'size' parameter"
    )


def input_size(spec: ModelSpec) -> tuple[int, int]:
    """Height and width; the definition must fix them."""
    if len(spec.inputs) != 1 or spec.inputs[0].kind is not StreamKind.IMAGE:
        raise InvalidInputError("the built-in networks take exactly one image")
    shape = spec.inputs[0].shape
    if len(shape) != 3 or shape[0] is None or shape[1] is None or shape[0] % 8 or shape[1] % 8:
        raise InvalidInputError("the input shape must be (height, width, 3), multiples of 8")
    return shape[0], shape[1]
