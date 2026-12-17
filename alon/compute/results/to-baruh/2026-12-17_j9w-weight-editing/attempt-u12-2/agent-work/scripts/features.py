"""Rebuild the 4-frame inputs of a scoring call from its trace, compute the 3136 conv features
(protected layers, unchanged), and check that forward() reproduces the recorded Q values.

python features.py CALL   -> work/cache/featCALL.npz  (feat float16 (N,3136), exact mask (N,))
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mario_tool import forward, read_npz  # forward() is allowed for analysis

call = int(sys.argv[1])
folder = ROOT / "log" / "calls" / f"{call:03d}"
t = dict(np.load(folder / "trace.npz"))
w = read_npz(folder / "weights.npz")
tw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
ep, pic = t["episode"], t["picture"]
N = len(ep)
# index of decision j-k within same episode (clamped to first recorded decision of the episode)
first = np.zeros(N, np.int64)
for e in np.unique(ep):
    m = np.flatnonzero(ep == e)
    first[m] = m[0]
idx = np.stack([np.maximum(np.arange(N) - k, first) for k in (3, 2, 1, 0)], 1)  # oldest first
exact = (np.arange(N) - first) >= 3


def conv_feats(x):
    x = x.float().div_(255.0)
    x = F.relu(F.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
    x = F.relu(F.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x


feats = np.zeros((N, 3136), np.float16)
qs = np.zeros((N, 12), np.float32)
torch.set_num_threads(4)
with torch.no_grad():
    for s in range(0, N, 512):
        b = torch.from_numpy(pic[idx[s:s + 512]])
        f = conv_feats(b)
        feats[s:s + 512] = f.numpy().astype(np.float16)
        q, _ = forward(tw, b)
        qs[s:s + 512] = q.numpy()
err = np.abs(qs - t["q"]).max(1)
print(f"N={N} exact={exact.sum()} max|dq| exact={err[exact].max():.2e}  inexact={err[~exact].max():.2e}")
same = (qs.argmax(1) == t["q"].argmax(1))
print(f"argmax agreement: exact {same[exact].mean():.4f}, inexact {same[~exact].mean():.4f}")
out = ROOT / "work" / "cache"
out.mkdir(exist_ok=True)
np.savez(out / f"feat{call:03d}.npz", feat=feats, exact=exact, idx=idx)
print("saved", out / f"feat{call:03d}.npz")
