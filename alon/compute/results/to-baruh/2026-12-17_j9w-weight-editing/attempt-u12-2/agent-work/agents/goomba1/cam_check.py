"""goomba1: sanity checks of cam: cluster of start frames, outliers of Mario screen x, monotonicity within episodes."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
x, ep, step = t["x_before"], t["episode"], t["step"]
cid = np.load(OUT / "cid.npy")
c = np.load(OUT / "cam.npz")
idx, cam, coarse = c["idx"], c["cam"], c["coarse"]
st = np.flatnonzero(step == 0)
print("clusters of step-0 frames:", np.unique(cid[st], return_counts=True), "x:", np.unique(x[st]))
sp = x[idx] - cam
bad = (cam >= 0) & ((sp > 140) | (sp < 60))
print("outliers (ep, step, x, coarse, cam, screen):")
for k in np.flatnonzero(bad)[:30]:
    i = idx[k]
    print("  ", ep[i], step[i], x[i], round(float(coarse[k]), 1), cam[k], sp[k])
# monotonicity
for e in range(30):
    m = np.flatnonzero((ep[idx] == e) & (cam >= 0))
    d = np.diff(cam[m])
    if (d < 0).any() or (d > 16).any():
        print("ep", e, "non-monotone/jumps:", [(int(step[idx[m[j]]]), int(cam[m[j]]), int(cam[m[j + 1]])) for j in np.flatnonzero((d < 0) | (d > 16))][:6])
