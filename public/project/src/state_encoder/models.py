"""Networks and encoder files for the frozen state code (see the package docstring). torch only.

An encoder file (.pt) is a dict of tensors and plain values, loadable with weights_only=True:
    {"format": "state_encoder/1", "kind", "state_dict" (Encoder), "code_mean", "code_std", "meta"}
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import action_set

CODE_DIM = 32
KINDS = ("autoencoder", "next", "random")
FORMAT = "state_encoder/1"
# Encoder.net's layers that have weights: conv 32/8/4, conv 64/4/2, conv 64/3/1, Linear 3136 -> 32
SHAPES = {"0.weight": (32, 4, 8, 8), "0.bias": (32,), "2.weight": (64, 32, 4, 4), "2.bias": (64,),
          "4.weight": (64, 64, 3, 3), "4.bias": (64,), "7.weight": (CODE_DIM, 3136), "7.bias": (CODE_DIM,)}


class Encoder(nn.Module):
    """Floats in [0, 1] (B, 4, 84, 84) -> raw code (B, 32). The conv body is the tutorial CNN's."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(3136, CODE_DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    """Code (B, 32) -> the stack (B, 4, 84, 84), the encoder's mirror image."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CODE_DIM, 3136), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 64, 3, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2), nn.ReLU(),
            nn.ConvTranspose2d(32, 4, 8, 4))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Predictor(nn.Module):
    """One action ahead: z' = z + MLP([z, one-hot action]). rollout() applies it once per action."""

    def __init__(self, n_actions: int = len(action_set.current()), hidden: int = 256) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.net = nn.Sequential(nn.Linear(CODE_DIM + n_actions, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                 nn.ReLU(), nn.Linear(hidden, CODE_DIM))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, F.one_hot(a, self.n_actions).to(z.dtype)], dim=1))

    def rollout(self, z: torch.Tensor, actions: torch.Tensor) -> list[torch.Tensor]:
        """actions (B, K) -> [prediction after 1, ..., K actions]."""
        out = []
        for k in range(actions.shape[1]):
            z = self(z, actions[:, k])
            out.append(z)
        return out


class FrozenCode(nn.Module):
    """A pretrained Encoder + fixed standardisation, with every weight stored as a BUFFER.

    Buffers (not Parameters) because that makes "frozen" structural: they are in state_dict() (so a
    PPO checkpoint contains the encoder and needs no other file), but not in parameters() (so no
    optimizer, gradient or gradient clipping sees them), and SB3's orthogonal initialisation, which
    rewrites every nn.Conv2d / nn.Linear of a features extractor, does not find them. There is no
    dropout or batch norm, so train and eval mode are the same function.
    """

    def __init__(self) -> None:
        super().__init__()
        for key, shape in SHAPES.items():
            self.register_buffer("enc_" + key.replace(".", "_"), torch.zeros(shape))
        self.register_buffer("code_mean", torch.zeros(CODE_DIM))
        self.register_buffer("code_std", torch.ones(CODE_DIM))

    @torch.no_grad()
    def load(self, blob: dict) -> None:
        """Copy in place from load_encoder_file()."""
        for key in SHAPES:
            getattr(self, "enc_" + key.replace(".", "_")).copy_(blob["state_dict"]["net." + key])
        self.code_mean.copy_(blob["code_mean"])
        self.code_std.copy_(blob["code_std"])

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(F.conv2d(x, self.enc_0_weight, self.enc_0_bias, stride=4))
        x = F.relu(F.conv2d(x, self.enc_2_weight, self.enc_2_bias, stride=2))
        x = F.relu(F.conv2d(x, self.enc_4_weight, self.enc_4_bias, stride=1))
        x = F.linear(x.flatten(1), self.enc_7_weight, self.enc_7_bias)
        return (x - self.code_mean) / self.code_std


def make_encoder(seed: int) -> Encoder:
    """The seeded initial encoder (torch's default init), without touching the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)  # CPU only (torch.manual_seed also reseeds CUDA)
        return Encoder()


def tensors_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_encoder_file(path: Path, kind: str, encoder: Encoder, mean: torch.Tensor, std: torch.Tensor,
                      meta: dict) -> str:
    """Write the encoder file; returns its SHA256."""
    if kind not in KINDS:
        raise ValueError(kind)
    torch.save({"format": FORMAT, "kind": kind,
                "state_dict": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                "code_mean": mean.detach().cpu().clone(), "code_std": std.detach().cpu().clone(), "meta": meta}, path)
    return file_sha256(path)


def load_encoder_file(path: str | Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    for key, shape in SHAPES.items():
        got = tuple(blob["state_dict"]["net." + key].shape)
        if got != shape:
            raise ValueError(f"{path}: net.{key} has shape {got}, expected {shape}")
    if not (torch.isfinite(blob["code_mean"]).all() and (blob["code_std"] > 0).all()):
        raise ValueError(f"{path}: bad code_mean / code_std")
    return blob
