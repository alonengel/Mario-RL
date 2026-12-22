"""Helpers for reading traces and running the network offline (no game play)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (only forward() is used)

ACT = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
CH = ".#eM"


def load_w(path=None):
    return dict(np.load(path or ROOT / "base.npz"))


def load_trace(call):
    d = ROOT / "log" / "calls" / f"{call:03d}"
    t = dict(np.load(d / "trace.npz"))
    r = json.loads((d / "result.json").read_text())
    return t, r


def stacks(t):
    """(N,4,13,16) stacks rebuilt from the newest pictures; valid[i] False where the 3 older frames are unknown."""
    pic, ep, st = t["picture"], t["episode"], t["step"]
    n = len(pic)
    s = np.zeros((n, 4, 13, 16), np.uint8)
    valid = np.zeros(n, bool)
    for i in range(n):
        ok = i >= 3 and ep[i - 3] == ep[i] and st[i - 3] == st[i] - 3
        if ok:
            s[i] = pic[i - 3:i + 1]
            valid[i] = True
        else:
            s[i] = pic[i]
    return s, valid


def run(w, maps):
    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
    with torch.no_grad():
        q, h = forward(tw, torch.from_numpy(np.ascontiguousarray(maps)))
    return q.numpy(), h.numpy()


def feats(w, maps):
    """conv3 output (B,64,7,8) and conv1 output."""
    import torch.nn.functional as F
    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
    x = torch.from_numpy(np.ascontiguousarray(maps))
    with torch.no_grad():
        x = (x.unsqueeze(2) == torch.arange(4, dtype=x.dtype).view(1, 1, -1, 1, 1)).float().flatten(1, 2)
        c1 = F.relu(F.conv2d(x, tw["1.weight"], tw["1.bias"], padding=1))
        c3 = F.relu(F.conv2d(c1, tw["3.weight"], tw["3.bias"], stride=2, padding=1))
    return c3.numpy(), c1.numpy()


def show(pic):
    return "\n".join("".join(CH[v] for v in row) for row in pic)


def show_side(pics, sep="   "):
    lines = []
    for r in range(13):
        lines.append(sep.join("".join(CH[v] for v in p[r]) for p in pics))
    return "\n".join(lines)
