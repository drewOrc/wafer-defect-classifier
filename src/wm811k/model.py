from __future__ import annotations

import torch
from torch import nn

from wm811k import CLASSES


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class WaferCNN(nn.Module):
    """Three conv blocks and global average pooling; about 24k parameters."""

    def __init__(self, n_classes: int = len(CLASSES), radius_channel: bool = False) -> None:
        super().__init__()
        self.radius_channel = radius_channel
        c_in = 2 if radius_channel else 1
        self.features = nn.Sequential(_block(c_in, 16), _block(16, 32), _block(32, 64))
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.radius_channel:
            # same for every wafer: position without the wafer outline
            x = torch.cat([x, radius_grid(x.shape[-1]).expand(len(x), 1, -1, -1)], dim=1)
        return self.head(self.features(x).mean(dim=(2, 3)))


class _Residual(nn.Module):
    """Two 3x3 convs with a skip; stride 2 halves the map and a 1x1 conv matches the skip."""

    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and c_in == c_out
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.body(x) + self.skip(x))


class ResidualCNN(WaferCNN):
    """A small residual network on the same input and head as WaferCNN; about 156k parameters."""

    def __init__(self, n_classes: int = len(CLASSES), radius_channel: bool = False) -> None:
        super().__init__(n_classes, radius_channel)
        c_in = 2 if radius_channel else 1
        self.features = nn.Sequential(
            nn.Conv2d(c_in, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            _Residual(16, 16, 1),
            _Residual(16, 32, 2),
            _Residual(32, 64, 2),
            _Residual(64, 64, 2),
        )


def radius_grid(size: int) -> torch.Tensor:
    """Distance from the map centre, 1 at the edge midpoints, shape (1, 1, size, size)."""
    c = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2 - 1
    return torch.sqrt(c[None, :] ** 2 + c[:, None] ** 2)[None, None]


def to_tensor(maps) -> torch.Tensor:
    """uint8 maps in {0, 1, 2} of shape (N, H, W) to float (N, 1, H, W) in [0, 1]."""
    return torch.as_tensor(maps, dtype=torch.float32).unsqueeze(1) / 2.0
