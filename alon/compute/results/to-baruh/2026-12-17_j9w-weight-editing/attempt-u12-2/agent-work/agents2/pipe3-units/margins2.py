"""Margins per class and x bin (unique gap rows, current network). Uses gaprows.npy from margins.py."""
import numpy as np

from common import HAS_A, ME, SHORT

rows = np.load(ME / "gaprows.npy", allow_pickle=True)
cls = np.array([r[5] for r in rows])
x = np.array([r[3] for r in rows])
h = np.array([r[4] for r in rows])
pA = np.array([r[6] for r in rows])
Q = np.stack([r[7] for r in rows])
dA = Q[:, HAS_A].max(1) - Q[:, ~HAS_A].max(1)
bins = [(641, 660), (660, 680), (680, 700), (700, 712), (712, 723)]
for k in ["FALL", "APEX", "LANDF", "LANDH", "GNDF", "RISE1", "RISE2", "RISE3"]:
    for prev in (False, True):
        line = []
        for b0, b1 in bins:
            m = (cls == k) & (pA == prev) & (x >= b0) & (x < b1)
            if m.sum() == 0:
                line.append(f"{b0}-{b1}: -")
                continue
            line.append(f"{b0}-{b1}: n{m.sum():3d} A{100 * (dA[m] > 0).mean():4.0f}% med{np.median(dA[m]):+6.2f}")
        if any(not s.endswith("-") for s in line):
            print(f"{k:6s} {'A' if prev else '-'} | " + " | ".join(line))
