"""Our encoder-decoder with a discrete code: finite scalar quantization (Mentzer et al. 2023,
https://arxiv.org/abs/2309.15505).

Encoder: B2's Nature CNN on the last two frames -> d numbers, each squashed and rounded to L_i levels
(straight-through gradient). The tuple of rounded values is the state id: no codebook, no collapse.
Decoder: from the code, redraw the current frame, and (with the action) predict the next frame, so the
code is pushed to keep what decides what happens next (the Markov part), not only the looks.
"""
from __future__ import annotations

import torch
from torch import nn

import action_set

N_ACTIONS = len(action_set.current())


def round_ste(z: torch.Tensor) -> torch.Tensor:
    return z + (z.round() - z).detach()


class FSQ(nn.Module):
    def __init__(self, levels) -> None:
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32))

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        half = (self.levels - 1) * (1 - 1e-3) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (quantized values for the decoder, integer codes 0..L-1)."""
        q = round_ste(self.bound(z))
        codes = (q.detach() + (self.levels // 2)).long()
        return q / (self.levels // 2), codes


class FSQAutoencoder(nn.Module):
    def __init__(self, levels) -> None:
        super().__init__()
        d = len(levels)
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, d),
            nn.BatchNorm1d(d, affine=False))   # keeps every dim spread over its levels; without it the
        # outputs drifted to |h| ~ 20-40, tanh saturated and all frames got one code (2026-12-10)
        self.fsq = FSQ(levels)

        def decoder(extra: int) -> nn.Module:
            return nn.Sequential(
                nn.Linear(d + extra, 512), nn.ReLU(), nn.Linear(512, 3136), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
                nn.ConvTranspose2d(64, 64, 3, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2), nn.ReLU(),
                nn.ConvTranspose2d(32, 1, 8, 4), nn.Sigmoid())

        self.redraw = decoder(0)
        self.predict = decoder(N_ACTIONS)

    def encode_codes(self, x: torch.Tensor) -> torch.Tensor:
        return self.fsq(self.encoder(x))[1]

    def forward(self, x: torch.Tensor, action: torch.Tensor):
        q, codes = self.fsq(self.encoder(x))
        a = nn.functional.one_hot(action, N_ACTIONS).float()
        return self.redraw(q), self.predict(torch.cat([q, a], dim=1)), codes
