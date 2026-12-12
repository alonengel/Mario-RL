"""Front-ends: the last two 84x84 grey frames -> [fine, medium, coarse] integer ids.

    downscale:H,W,L   Go-Explore style (Ecoffet et al. 2019): HUD rows masked, block mean to H x W,
                      L grey levels, both frames. No learning. Coarser ids: half the size, half the levels.
    fsq:<file>        our encoder-decoder (fit.py): CNN encoder -> d bounded numbers -> rounded to
                      FSQ levels (Mentzer et al. 2023). The code is the id. Coarser: each level // 2, // 4.
    dino:<file>       open pretrained DINOv2 ViT-S/14 (Oquab et al. 2023, Apache-2.0), CLS token of each
                      frame -> PCA 32 -> nearest of k-means centres; three codebooks (fine/medium/coarse).

Fitted files (fsq, dino) are made by fit.py from frames collected outside the 1M-step budget, as B2 did.
"""
from __future__ import annotations

import hashlib

import numpy as np

HUD_ROWS = 12          # NES HUD = top 32 of 240 rows -> ~11.2 of 84; masked so score/time don't split states


def _hash(*arrays: np.ndarray) -> int:
    h = hashlib.blake2b(digest_size=8)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return int.from_bytes(h.digest(), "little") >> 1          # 63-bit, fits int64


def last_two(obs) -> np.ndarray:
    o = np.asarray(obs)
    return o[-2:] if o.ndim == 3 else np.stack([o, o])


class Downscale:
    def __init__(self, h: int, w: int, levels: int) -> None:
        self.shapes = [(h, w, levels), (max(h // 2, 1), max(w // 2, 1), max(levels // 2, 2)),
                       (max(h // 4, 1), max(w // 4, 1), 2)]
        self.name = f"downscale:{h},{w},{levels}"

    @staticmethod
    def _pool(frames: np.ndarray, h: int, w: int) -> np.ndarray:
        f = frames[:, HUD_ROWS:, :].astype(np.float32)
        rows = np.linspace(0, f.shape[1], h + 1).astype(int)
        cols = np.linspace(0, f.shape[2], w + 1).astype(int)
        r = np.add.reduceat(f, rows[:-1], axis=1) / np.diff(rows)[None, :, None]
        return np.add.reduceat(r, cols[:-1], axis=2) / np.diff(cols)[None, None, :]

    def keys(self, obs) -> list[int]:
        fr = last_two(obs)
        out = []
        for h, w, lv in self.shapes:
            q = np.minimum((self._pool(fr, h, w) * lv / 256.0).astype(np.uint8), lv - 1)
            out.append(_hash(q))
        return out

    def reset(self) -> None:
        pass


class FSQFrontend:
    def __init__(self, path: str, device: str = "cpu") -> None:
        import torch
        from .fsq import FSQAutoencoder

        ck = torch.load(path, map_location=device, weights_only=False)
        self.model = FSQAutoencoder(ck["levels"]).to(device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.levels, self.device, self.torch = np.array(ck["levels"]), device, torch
        self.name = f"fsq:{list(ck['levels'])}"

    def codes(self, pairs: np.ndarray) -> np.ndarray:
        """(N, 2, 84, 84) uint8 -> (N, d) int codes in [0, L-1]."""
        t = self.torch
        with t.no_grad():
            x = t.from_numpy(np.ascontiguousarray(pairs)).to(self.device).float() / 255.0
            return self.model.encode_codes(x).cpu().numpy()

    def keys_from_codes(self, c: np.ndarray) -> list[int]:
        return [_hash(c.astype(np.int16)), _hash((c // 2).astype(np.int16)), _hash((c // 4).astype(np.int16))]

    def keys(self, obs) -> list[int]:
        return self.keys_from_codes(self.codes(last_two(obs)[None])[0])

    def reset(self) -> None:
        pass


class DinoFrontend:
    def __init__(self, path: str, device: str = "cuda") -> None:
        import torch

        z = np.load(path)
        self.torch, self.device = torch, device
        self.model = load_dino(device)
        self.mean = torch.from_numpy(z["pca_mean"]).to(device)
        self.proj = torch.from_numpy(z["pca_proj"]).to(device)            # (768, 32)
        self.books = [torch.from_numpy(z[f"centres_{i}"]).to(device) for i in range(3)]
        self.name = f"dino:{[len(b) for b in self.books]}"
        self.cache: dict[bytes, object] = {}

    def embed_frames(self, frames: np.ndarray):
        """(N, 84, 84) uint8 -> (N, 384) CLS features on the device."""
        return dino_cls(self.model, frames, self.device)

    def reduce(self, feats):
        return (feats - self.mean) @ self.proj

    def assign(self, z) -> np.ndarray:
        """(N, 32) -> (N, 3) centre index per codebook."""
        t = self.torch
        return t.stack([t.cdist(z, b).argmin(dim=1) for b in self.books], dim=1).cpu().numpy()

    def keys(self, obs) -> list[int]:
        fr = last_two(obs)
        feats = []
        for f in fr:                                   # the previous frame's features are cached
            k = hashlib.blake2b(f.tobytes(), digest_size=8).digest()
            if k not in self.cache:
                if len(self.cache) > 8:
                    self.cache.clear()
                self.cache[k] = self.embed_frames(f[None])[0]
            feats.append(self.cache[k])
        z = self.reduce(self.torch.cat(feats)[None])
        return [int(i) for i in self.assign(z)[0]]

    def reset(self) -> None:
        self.cache.clear()


def load_dino(device: str):
    import os

    import torch

    os.environ.setdefault("TORCH_HOME", r"A:\courses\reinforcement learning\project\models\torch")
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    return m.to(device).eval()


def dino_cls(model, frames: np.ndarray, device: str):
    """Grey 84x84 -> 3 channels, 224x224 (16 x 16 patches of 14), ImageNet normalisation -> CLS (384)."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(frames)).to(device).float().div(255.0)[:, None]
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
        return model((x - mean) / std).clone()     # a view would keep all 257 tokens alive


def make_frontend(spec: str, device: str = "cpu"):
    kind, _, arg = spec.partition(":")
    if kind == "downscale":
        h, w, lv = (int(v) for v in arg.split(","))
        return Downscale(h, w, lv)
    if kind == "fsq":
        return FSQFrontend(arg, device)
    if kind == "dino":
        return DinoFrontend(arg, device)
    raise ValueError(f"unknown front-end {spec!r}")
