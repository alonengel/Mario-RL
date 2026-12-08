"""The grid network, one body for both algorithms.

    (4, 13, 16) class ids -> one-hot (16, 13, 16) -> Conv 32 3x3 pad 1 -> ReLU
      -> Conv 64 3x3 stride 2 pad 1 -> ReLU -> flatten 64*7*8 = 3584 -> Linear 512 -> ReLU -> head(s)

DDQN: baseline_ddqn.net.MarioNet builds it when the input is (C, 13, 16) (head: Linear 512 -> Q, or the
DuelingHead on the 3584 features). PPO: GridCNN, with SB3's policy and value heads on the 512 features.
The input is class ids 0..3 (uint8 or float), never divided by 255. There is no --fast-layers variant.
"""
from __future__ import annotations

import torch
from torch import nn

from .grid import GRID_SHAPE, N_CLASSES

FLAT = 64 * 7 * 8
FEATURES_DIM = 512


class OneHotGrid(nn.Module):
    """(B, C, H, W) class ids -> (B, C * N_CLASSES, H, W) float one-hot (frame 0's classes first)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        classes = torch.arange(N_CLASSES, device=x.device, dtype=x.dtype).view(1, 1, -1, 1, 1)
        return (x.unsqueeze(2) == classes).float().flatten(1, 2)


def build_grid_body(in_frames: int) -> list[nn.Module]:
    return [OneHotGrid(),
            nn.Conv2d(in_frames * N_CLASSES, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()]


def build_grid_net(in_frames: int, n_actions: int, dueling: bool = False) -> nn.Sequential:
    """The DDQN network."""
    from baseline_ddqn.net import DuelingHead  # here, not at the top: baseline_ddqn.net imports us

    body = build_grid_body(in_frames)
    if dueling:
        return nn.Sequential(*body, DuelingHead(FLAT, n_actions, FEATURES_DIM))
    return nn.Sequential(*body, nn.Linear(FLAT, FEATURES_DIM), nn.ReLU(), nn.Linear(FEATURES_DIM, n_actions))


def is_grid_shape(shape) -> bool:
    return len(shape) == 3 and tuple(shape[1:]) == GRID_SHAPE
