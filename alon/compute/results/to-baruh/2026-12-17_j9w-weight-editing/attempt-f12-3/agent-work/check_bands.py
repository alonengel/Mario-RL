"""Offline check of a network with band units on recorded states: check_bands.py CALL NEW.npz
Shows, by no-scroll level s, how often the chosen action would hold A before and after."""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, head, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call, new = int(sys.argv[1]), load_w(sys.argv[2])
old = load_w(f"log/calls/{call:03d}/weights.npz")
tr, res = load_call(call)
idx, st = stacks(tr)
f = feats(new, st).astype(np.float64)
q1, h1 = head({k: new[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias")}, f)
q0, h0 = head({k: old[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias")}, f)
print("check: old network recomputed vs recorded q, max abs diff", np.abs(q0 - tr["q"][idx]).max())
s = h0[:, 349] + h0[:, 322]
b0, b1 = q0.argmax(1), q1.argmax(1)
A = [2, 4, 5, 7, 9]
x = tr["x_before"][idx].astype(int)
ep = tr["episode"][idx]
dx = np.zeros(len(x), int)
dx[:-1] = np.where(ep[1:] == ep[:-1], x[1:] - x[:-1], 0)
print("s band: n | holds A before -> after | chosen after")
for lo, hi in ((-1, 0.5), (0.5, 3), (3, 5), (5, 7), (7, 9), (9, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 36), (36, 40), (40, 42), (42, 43), (43, 44.5), (44.5, 45.5), (45.5, 50), (50, 51), (51, 53), (53, 54), (54, 100)):
    m = (s >= lo) & (s < hi)
    if m.sum() == 0:
        continue
    print(f"  [{lo:5.1f},{hi:5.1f}): n={m.sum():5d} | {np.isin(b0[m], A).mean():.2f} -> {np.isin(b1[m], A).mean():.2f} | "
          + str({ACT[i]: int((b1[m] == i).sum()) for i in range(12) if (b1[m] == i).sum()}))
ch = b0 != b1
print("changed choices:", ch.sum(), "of", len(b0), "; of them with moving x (dx != 0):", int((ch & (dx != 0)).sum()))
print("max |Q change| where s < 40:", np.abs(q1 - q0)[s < 40].max() if (s < 40).any() else 0)
