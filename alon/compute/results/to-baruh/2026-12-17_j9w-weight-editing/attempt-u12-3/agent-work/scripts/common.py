"""Shared helpers for offline analysis of recorded traces (no game play here).

The trace stores, per decision, only the newest picture of the 4-picture input. Inside an episode the input of
decision i is [pic(i-3), pic(i-2), pic(i-1), pic(i)], so it can be rebuilt exactly for every decision with at
least 3 recorded decisions before it in the same episode (the random-start frames are not recorded).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]


def call_dir(call):
    return ROOT / "log" / "calls" / f"{int(call):03d}"


def load_trace(call):
    t = dict(np.load(call_dir(call) / "trace.npz"))
    res = json.loads((call_dir(call) / "result.json").read_text())
    return t, res


def load_weights(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def stack_index(t):
    """For each row: indices of the 4 rows forming its input, or -1 where not reconstructible."""
    ep = t["episode"]
    n = len(ep)
    idx = np.full((n, 4), -1, np.int64)
    pos = np.zeros(n, np.int64)  # position of the row inside its episode
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        pos[rows] = np.arange(len(rows))
    for k in range(4):
        src = np.arange(n) - (3 - k)
        ok = pos >= (3 - k)
        idx[ok, k] = src[ok]
    valid = (idx >= 0).all(1)
    return idx, valid, pos


def run_forward(w, t, rows=None, batch=512):
    """Q values and hidden activations for the reconstructible rows (or a given subset of them)."""
    import torch
    from mario_tool import forward

    idx, valid, _ = stack_index(t)
    if rows is None:
        rows = np.flatnonzero(valid)
    rows = np.asarray(rows)
    assert valid[rows].all(), "some rows are not reconstructible"
    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
    pics = t["picture"]
    qs, hs = [], []
    torch.set_num_threads(4)
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            x = torch.from_numpy(pics[idx[r]])  # (B, 4, 84, 84) uint8
            q, h = forward(tw, x)
            qs.append(q.numpy())
            hs.append(h.numpy())
    return rows, np.concatenate(qs), np.concatenate(hs)


def cached_features(call):
    """(rows, features float16 (n, 3136)) for all reconstructible rows of a call; cached in work/cache/."""
    path = ROOT / "work" / "cache" / f"feat_{int(call):03d}.npz"
    if path.is_file():
        z = np.load(path)
        return z["rows"], z["feat"]
    t, _ = load_trace(call)
    rows, f = conv_features(t)
    path.parent.mkdir(exist_ok=True)
    np.savez(path, rows=rows, feat=f.astype(np.float16))
    return rows, f.astype(np.float16)


def conv_features(t, rows=None, batch=512):
    """The 3136 flattened conv features (input of Linear 7) for reconstructible rows. Protected layers only."""
    import torch
    import torch.nn.functional as F

    w = load_weights(ROOT / "base.npz")
    idx, valid, _ = stack_index(t)
    if rows is None:
        rows = np.flatnonzero(valid)
    rows = np.asarray(rows)
    tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}
    out = []
    torch.set_num_threads(4)
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            x = torch.from_numpy(t["picture"][idx[r]]).float().div_(255.0)
            x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
            x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
            x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
            out.append(x.numpy())
    return rows, np.concatenate(out)
