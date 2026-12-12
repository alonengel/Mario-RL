"""Recompute conv features (3136) for each trace row of a call by rebuilding the 4-picture stack. Saves work/feats_CALL.npz"""
import numpy as np, sys, torch
import torch.nn.functional as F
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
w = {k: torch.from_numpy(v) for k, v in np.load("base.npz").items()}
ep = t["episode"]; pic = t["picture"]
n = ep.size
valid = np.zeros(n, bool)
stack = np.zeros((n, 4, 84, 84), np.uint8)
for i in range(n):
    if i >= 3 and ep[i-3] == ep[i]:
        stack[i] = pic[i-3:i+1]; valid[i] = True
def conv(x):
    x = x.float().div(255.0)
    for i, stride in ((0, 4), (2, 2)):
        x = F.relu(F.conv2d(F.pixel_unshuffle(x, stride), w[f"{i}.conv.weight"], w[f"{i}.conv.bias"]))
    return F.relu(F.conv2d(x, w["4.weight"], w["4.bias"])).flatten(1)
out = []
with torch.no_grad():
    for s in range(0, n, 512):
        out.append(conv(torch.from_numpy(stack[s:s+512])).numpy())
f = np.concatenate(out)
h = np.maximum(f @ w["7.weight"].numpy().T + w["7.bias"].numpy(), 0)
qq = h @ w["9.weight"].numpy().T + w["9.bias"].numpy()
err = np.abs(qq - t["q"])[valid].max()
print("valid rows", valid.sum(), "of", n, "max q err on valid", err)
np.savez(f"work/feats_{call}.npz", f=f.astype(np.float32), valid=valid)
print("feature stats: mean", f.mean(), "frac>0", (f>0).mean(), "max", f.max())
