"""Rebuild the 4-picture inputs from a trace, compute the protected conv features (3136 per decision) with the
exact ops of mario_tool.forward(), and check them against the recorded hidden activations.
Writes work/feat_CALL.npz: feat (N, 3136) float32 (NaN rows where the stack cannot be rebuilt), ok (N,) bool.
usage: feats.py CALL
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
w = {k: torch.from_numpy(v) for k, v in np.load(ROOT / "base.npz").items()}
ep, pics = t["episode"], t["picture"]
N = len(ep)
ok = np.zeros(N, bool)
for i in range(3, N):
    ok[i] = ep[i] == ep[i - 3]
idx = np.flatnonzero(ok)
stack = np.stack([pics[idx - 3], pics[idx - 2], pics[idx - 1], pics[idx]], axis=1)  # oldest first


def conv_features(xu8):
    x = torch.from_numpy(xu8).float().div_(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), w[f"{i}.conv.weight"], w[f"{i}.conv.bias"]))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)


feat = np.full((N, 3136), np.nan, np.float32)
with torch.no_grad():
    for s in range(0, len(idx), 512):
        feat[idx[s:s + 512]] = conv_features(stack[s:s + 512]).numpy()
    hid = F.relu(F.linear(torch.from_numpy(feat[idx]), w["7.weight"], w["7.bias"])).numpy()
    q = F.linear(torch.from_numpy(hid), w["9.weight"], w["9.bias"]).numpy()
err_h = np.abs(hid - t["hidden"][idx].astype(np.float32)).max()
err_q = np.abs(q - t["q"][idx]).max()
print(f"rebuilt {len(idx)}/{N} rows; max |hidden diff| {err_h:.4f}, max |q diff| {err_q:.5f}")
np.savez(ROOT / "work" / f"feat_{call:03d}.npz", feat=feat, ok=ok)
