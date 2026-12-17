"""Helpers for synthetic probes: protected conv layers of base.npz (exact forward up to the Linear-7 input),
Mario template pasting, panorama backgrounds. No game play."""
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

from auclib import OUT, ROOT, load_weights
from s7_sprite import PX, bg_frame  # noqa: F401

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402,F401

TM = np.load(OUT / "sprite.npz")["tmpl"]  # (9,7), feet = last row, centre col 3
_w = load_weights(ROOT / "base.npz")
_tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in _w.items()}
S_ALL = np.load(ROOT / "work/analysis/jump-phase/loc.npz")["S"]


def conv(x):
    """uint8 (B,4,84,84) -> conv features (B,3136) float32."""
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 512):
            xb = torch.from_numpy(x[s:s + 512]).float().div_(255.0)
            xb = Fn.relu(Fn.conv2d(xb, _tw["0.weight"], _tw["0.bias"], stride=4))
            xb = Fn.relu(Fn.conv2d(xb, _tw["2.weight"], _tw["2.bias"], stride=2))
            xb = Fn.relu(Fn.conv2d(xb, _tw["4.weight"], _tw["4.bias"])).flatten(1)
            out.append(xb.numpy())
    return np.concatenate(out)


def paste(img, feet, col, tm=None):
    tm = TM if tm is None else tm
    out = img.copy()
    for i in range(tm.shape[0]):
        for k in range(tm.shape[1]):
            r, c = feet - tm.shape[0] + 1 + i, col - tm.shape[1] // 2 + k
            if 0 <= r < 84 and 0 <= c < 84:
                out[r, c] += tm[i, k]
    return out
