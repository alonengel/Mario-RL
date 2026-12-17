"""Rebuild the network inputs of a scoring call from its trace and compute the 3136 conv features.

usage: python feats.py CALLDIR OUT.npz
Saves: idx (row in trace), feats (float16, N x 3136), and checks Q against the recorded q.
Only decisions with 3 earlier recorded decisions in the same episode are used (the stack is then exact).
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from mario_tool import forward  # noqa: E402  (forward only, allowed by the README)

d, out = sys.argv[1], sys.argv[2]
t = np.load(f"{d}/trace.npz")
w = {k: torch.from_numpy(v.copy()) for k, v in np.load(f"{d}/weights.npz").items()}
ep, pic, q = t["episode"], t["picture"], t["q"]
n = len(ep)
ok = np.zeros(n, bool)
ok[3:] = (ep[3:] == ep[:-3])
idx = np.flatnonzero(ok)


def conv_feats(x):
    x = x.float().div_(255.0)
    x = F.relu(F.conv2d(x, w["0.weight"], w["0.bias"], stride=4))
    x = F.relu(F.conv2d(x, w["2.weight"], w["2.bias"], stride=2))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)


feats = np.zeros((len(idx), 3136), np.float16)
maxerr = 0.0
B = 512
with torch.no_grad():
    for s in range(0, len(idx), B):
        ii = idx[s:s + B]
        x = np.stack([pic[ii - 3], pic[ii - 2], pic[ii - 1], pic[ii]], axis=1)
        xt = torch.from_numpy(x)
        f = conv_feats(xt)
        feats[s:s + B] = f.numpy().astype(np.float16)
        qq, _ = forward(w, xt)
        maxerr = max(maxerr, float(np.abs(qq.numpy() - q[ii]).max()))
print(f"{len(idx)} of {n} decisions rebuilt; max |Q - recorded Q| = {maxerr:.2e}")
np.savez(out, idx=idx, feats=feats)
