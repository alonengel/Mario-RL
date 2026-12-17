"""Feet-row jitter statistics: distribution of consecutive differences, and feet values near the ground."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
ep = t["episode"]
f = L["y"].astype(int)
top = L["top"].astype(int)
same = np.r_[False, ep[1:] == ep[:-1]]
d = np.r_[0, np.diff(f)]
d[~same] = 99
print("delta feet histogram (-12..12):", {int(k): int(v) for k, v in zip(*np.unique(np.clip(d[same], -12, 12), return_counts=True))})
dtop = np.r_[0, np.diff(top)]
print("delta top histogram (-12..12):", {int(k): int(v) for k, v in zip(*np.unique(np.clip(dtop[same], -12, 12), return_counts=True))})
# 3-frame resting runs: feet values
same2 = np.r_[False, False, (ep[2:] == ep[1:-1]) & (ep[1:-1] == ep[:-2])]
f1 = np.r_[0, f[:-1]]
f2 = np.r_[0, 0, f[:-2]]
rest = same2 & (np.abs(f - f1) <= 1) & (np.abs(f1 - f2) <= 1) & (np.abs(f - f2) <= 1)
print("resting frames:", int(rest.sum()))
print("feet of resting frames:", {int(k): int(v) for k, v in zip(*np.unique(f[rest], return_counts=True))})
# by level x bins: modal resting feet
x = t["x_before"].astype(int)
bins = x // 16
for b in np.unique(bins[rest]):
    m = rest & (bins == b)
    u, c = np.unique(f[m], return_counts=True)
    o = np.argsort(-c)
    if c.sum() >= 3:
        print(f"x {b * 16:4d}-{b * 16 + 15:4d}: n={c.sum():5d} feet " + " ".join(f"{u[j]}:{c[j]}" for j in o[:6]))
