"""Synthetic probe pictures: clean background + sprites cut from real frames; conv feature computation."""
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT

_t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
_pic, _ep, _st = _t["picture"], _t["episode"], _t["step"]
_w = dict(np.load(ROOT / "base.npz"))
TW = {k: torch.from_numpy(v.copy()) for k, v in _w.items()}


def frame(e, s):
    return _pic[np.flatnonzero((_ep == e) & (_st == s))[0]].astype(np.int16)


def make_bg():
    src = frame(26, 229)
    bg = np.full((84, 84), 137, np.int16)
    hud = frame(3, 112)[:12].copy()         # HUD text rows 5..11
    hud[:, :6] = 137                        # remove a cloud intruding at the left edge
    bg[:12] = hud
    ground = src[72:84, 42:63]              # one 21-column period of the ground (64 screen px)
    for c0 in range(0, 84, 21):
        w = min(21, 84 - c0)
        bg[72:84, c0:c0 + w] = ground[:, :w]
    return bg


def cut(e, s, r0, r1, c0, c1, tol=1):
    p = frame(e, s)[r0:r1, c0:c1]
    mask = np.abs(p - 137) > tol
    return p, mask


SPR = {
    "mario_jump": cut(3, 31, 49, 56, 37, 44),     # small Mario in the air, 7x7
    "goomba": cut(3, 31, 67, 73, 51, 57),         # goomba on the ground (rows 67..72)
    "pipe4": cut(1, 83, 50, 72, 40, 52),          # pipe 3 (4 tiles tall), rows 50..71
    "mario_stand": cut(26, 226, 66, 72, 37, 43),  # small Mario standing at pit edge
}


SPR["pipe4"][1][6:, 0] = False  # bush pixels next to the pipe body


def paste(img, name, r, c):
    p, m = SPR[name]
    h, w = p.shape
    out = img.copy()
    for i in range(h):
        for j in range(w):
            rr, cc = r + i, c + j
            if 0 <= rr < 84 and 0 <= cc < 84 and m[i, j]:
                out[rr, cc] = p[i, j]
    return out


def pit(img, c0, width=10):
    out = img.copy()
    out[72:84, max(c0, 0):min(c0 + width, 84)] = 137
    return out


def feats(stacks):
    """stacks: (B,4,84,84) int arrays (0..255) -> (B,64,7,7) conv features."""
    x = torch.from_numpy(np.asarray(stacks, np.float32)) / 255.0
    with torch.no_grad():
        x = F.relu(F.conv2d(x, TW["0.weight"], TW["0.bias"], stride=4))
        x = F.relu(F.conv2d(x, TW["2.weight"], TW["2.bias"], stride=2))
        x = F.relu(F.conv2d(x, TW["4.weight"], TW["4.bias"]))
    return x.numpy()


def static(img):
    return np.stack([img] * 4)
