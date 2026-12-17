"""goomba1: debug the 21-col shift idea (tolerant match, also ground rows across clusters)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep, step = t["picture"].astype(np.int16), t["x_before"], t["episode"], t["step"]
cid = np.load(OUT / "cid.npy")
i = np.flatnonzero((ep == 9) & (step == 37))[0]
f = pic[i]
print("frame", i, "x", x[i], "cid", cid[i])
print("row 76 of f:", f[76, :30].tolist())
for g in np.flatnonzero((cid == cid[i]) & (x > x[i] + 10) & (x < x[i] + 140))[:6]:
    G = pic[g]
    print("g ep", ep[g], "x", x[g], "row 76:", G[76, :30].tolist())
    res = []
    for sc in range(0, 50):
        a, b = f[30:72, 0:84 - sc], G[30:72, sc:84]
        ns = (np.abs(a - 137) > 3) | (np.abs(b - 137) > 3)
        res.append((float((np.abs(a[ns] - b[ns]) <= 4).mean()) if ns.sum() else 0, sc, int(ns.sum())))
    res.sort(reverse=True)
    print("   best tolerant shifts", [(round(s, 3), c, n) for s, c, n in res[:4]])
