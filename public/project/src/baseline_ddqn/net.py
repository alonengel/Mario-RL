"""MarioNet: the tutorial's CNN, with an online network and a frozen target copy.

    input (4, 84, 84) -> conv 32/8/4 -> ReLU -> conv 64/4/2 -> ReLU -> conv 64/3/1 -> ReLU
                      -> flatten 3136 -> Linear 512 -> ReLU -> Linear n_actions

fast_layers=True swaps the two strided convs for BlockConv, the same function written as
"pixel_unshuffle + 2x2 stride-1 conv". Idea and code: Alon (alon/compute/fast_layers.py on
branch alon/node-status). On the RX 7900 XTX it avoids MIOpen's slow kernels for strided
convs; on NVIDIA/CPU it gives no speed-up. It is initialised by copying the weights of the
standard layers, so with the same seed both variants start from the same function. Output
equivalence is checked by `python -m baseline_ddqn.selftest`.
Note: the state_dict keys differ between the two variants (conv.weight vs weight), so a
checkpoint must be loaded into a net built with the same --fast-layers setting.

dueling=True (train.py --dueling; off by default, so the default net is unchanged) replaces the
fully connected part with the dueling head of Wang et al. 2016 (course L09, "Dueling networks"):
two streams on the same conv features, each Linear 3136 -> 512 -> ReLU, ending in V(s) (1 output) and
A(s, a) (n_actions outputs), combined as Q(s, a) = V(s) + A(s, a) - mean_a A(s, a). The conv layers
keep their places (0-5), so --fast-layers works the same way; the head is layer 7 of the Sequential.

Input (C, 13, 16) (train.py --obs-type grid): the object-grid network of object_grid.net instead, on
class ids (no /255). It has no strided 8x8 / 4x4 convs, so fast_layers does nothing there.
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from object_grid.net import build_grid_net, is_grid_shape
from state_encoder.models import CODE_DIM, FrozenCode


class BlockConv(nn.Module):
    """Same function as nn.Conv2d(c_in, c_out, kernel_size=2*stride, stride=stride). Credit: Alon."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(in_channels * stride * stride, out_channels, kernel_size=2, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pixel_unshuffle(x, self.stride))  # s x s blocks -> channels, then 2x2

    @classmethod
    def from_strided(cls, strided: nn.Conv2d) -> "BlockConv":
        """Build a BlockConv that computes exactly what `strided` computes."""
        s = strided.stride[0]
        if strided.kernel_size != (2 * s, 2 * s) or strided.stride != (s, s) or strided.padding != (0, 0):
            raise ValueError("BlockConv needs kernel = 2*stride, square, no padding")
        block = cls(strided.in_channels, strided.out_channels, s).to(strided.weight.device)
        out_c, in_c = strided.out_channels, strided.in_channels
        # window pixel (s*i + a, s*j + b) == pixel (a, b) of block (i, j):
        # weight[o, c, s*i + a, s*j + b] -> weight[o, c*s*s + a*s + b, i, j]
        w = strided.weight.detach().view(out_c, in_c, 2, s, 2, s).permute(0, 1, 3, 5, 2, 4)
        with torch.no_grad():
            block.conv.weight.copy_(w.reshape(out_c, in_c * s * s, 2, 2))
            block.conv.bias.copy_(strided.bias.detach())
        return block


class DuelingHead(nn.Module):
    """Q(s, a) = V(s) + A(s, a) - mean_a A(s, a), from two streams on the flattened conv features.

    `value` is defined before `advantage`, so the last weight in a state_dict is the advantage
    output layer (n_actions rows), as the single head's is (generalization.loaders reads n_actions
    from it)."""

    def __init__(self, in_features: int, n_actions: int, hidden: int = 512) -> None:
        super().__init__()
        self.value = nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.advantage(x)
        return self.value(x) + a - a.mean(dim=1, keepdim=True)


def build_cnn(in_channels: int, n_actions: int, dueling: bool = False) -> nn.Sequential:
    """The tutorial's CNN, exactly (dueling=False), or its conv layers with DuelingHead."""
    if dueling:
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            DuelingHead(3136, n_actions),
        )
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(3136, 512),
        nn.ReLU(),
        nn.Linear(512, n_actions),
    )


def build_code_net(n_actions: int, dueling: bool = False) -> nn.Sequential:
    """train.py --encoder: frozen 32-number state code -> 256 ReLU -> 256 ReLU -> Q, the body of PPO's FrozenEncoderMLP.
    The code lives in buffers: in every checkpoint, never in the optimizer."""
    head = DuelingHead(256, n_actions, 256) if dueling else nn.Linear(256, n_actions)
    return nn.Sequential(FrozenCode(), nn.Linear(CODE_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), head)


def to_fast_layers(cnn: nn.Sequential) -> nn.Sequential:
    """Return a copy of `cnn` with layers 0 and 2 (the strided convs) replaced by BlockConv."""
    fast = copy.deepcopy(cnn)
    fast[0] = BlockConv.from_strided(cnn[0])
    fast[2] = BlockConv.from_strided(cnn[2])
    return fast


class MarioNet(nn.Module):
    """Online + target networks. forward(x, model="online"|"target"). x may be uint8 0..255."""

    def __init__(self, input_dim: tuple[int, int, int], n_actions: int, fast_layers: bool = False,
                 dueling: bool = False, code: bool = False) -> None:
        super().__init__()
        c, h, w = input_dim
        self.is_grid = is_grid_shape(input_dim)
        if self.is_grid:
            online = build_grid_net(c, n_actions, dueling=dueling)
        elif (h, w) == (84, 84):
            online = build_code_net(n_actions, dueling) if code else build_cnn(c, n_actions, dueling=dueling)
            if fast_layers:
                online = to_fast_layers(online)
        else:
            raise ValueError(f"expecting 84x84 pixels or a 13x16 object grid, got {h}x{w}")
        self.online = online
        self.target = copy.deepcopy(online)
        for p in self.target.parameters():  # Q_target is frozen; only synced from online
            p.requires_grad = False

    def forward(self, x: torch.Tensor, model: str = "online") -> torch.Tensor:
        if x.dtype == torch.uint8 and not self.is_grid:
            x = x.float().div_(255.0)  # the tutorial's Normalize(0, 255)
        if model == "online":
            return self.online(x)
        if model == "target":
            return self.target(x)
        raise ValueError(f"model must be 'online' or 'target', got {model!r}")

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())
