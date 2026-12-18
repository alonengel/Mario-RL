"""Helpers for reading traces and recomputing the network offline (no game playing)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (the exact computation; allowed by the README)

ACT = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def load_w(path=None):
    path = ROOT / "base.npz" if path is None else path
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_call(n):
    folder = ROOT / "log" / "calls" / f"{n:03d}"
    with np.load(folder / "trace.npz") as z:
        tr = {k: z[k] for k in z.files}
    res = json.loads((folder / "result.json").read_text())
    return tr, res


def stacks(tr):
    """(index of rows that have a full 4-stack inside the episode, uint8 stacks (N,4,84,84))."""
    ep, pic = tr["episode"], tr["picture"]
    n = len(ep)
    ok = np.zeros(n, bool)
    ok[3:] = (ep[3:] == ep[:-3])
    idx = np.flatnonzero(ok)
    st = np.stack([pic[idx - 3], pic[idx - 2], pic[idx - 1], pic[idx]], axis=1)
    return idx, st


def feats(w, st, bs=2048):
    """conv features (N,3136) float32 for uint8 stacks."""
    import torch.nn.functional as F
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(st), bs):
            x = torch.from_numpy(st[i:i + bs]).float().div_(255.0)
            x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
            x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
            x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
            out.append(x.numpy())
    return np.concatenate(out)


def head(w, f):
    """(q, hidden) from conv features with the editable layers of w."""
    h = np.maximum(f @ w["7.weight"].T + w["7.bias"], 0)
    return h @ w["9.weight"].T + w["9.bias"], h


def qh(w, st, bs=2048):
    tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
    qs, hs = [], []
    with torch.no_grad():
        for i in range(0, len(st), bs):
            q, h = forward(tw, torch.from_numpy(st[i:i + bs].copy()))
            qs.append(q.numpy()); hs.append(h.numpy())
    return np.concatenate(qs), np.concatenate(hs)


def episodes(tr):
    """list of (episode, slice) for each episode in the trace."""
    ep = tr["episode"]
    out = []
    start = 0
    for i in range(1, len(ep) + 1):
        if i == len(ep) or ep[i] != ep[start]:
            out.append((int(ep[start]), slice(start, i)))
            start = i
    return out


def ascii_pic(p, step=2):
    """rough text rendering of an 84x84 picture (values 0..255)."""
    chars = " .:-=+*#%@"
    p = np.asarray(p, dtype=np.float32)
    rows = []
    for r in range(0, 84, step):
        rows.append("".join(chars[min(9, int(v / 25.6))] for v in p[r, ::1]))
    return "\n".join(rows)
