"""Offline check on recorded states of a call: old (the network that made the trace) vs new network, by sigma band.
check_sigma.py CALL NEW.npz"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, head, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call, new = int(sys.argv[1]), load_w(sys.argv[2])
old = load_w(f"log/calls/{call:03d}/weights.npz")
base = load_w()
tr, res = load_call(call)
idx, st = stacks(tr)
f = feats(new, st).astype(np.float64)
keys = ("7.weight", "7.bias", "9.weight", "9.bias")
q1, h1 = head({k: new[k].astype(np.float64) for k in keys}, f)
q0, h0 = head({k: old[k].astype(np.float64) for k in keys}, f)
W7, b7 = base["7.weight"].astype(np.float64), base["7.bias"].astype(np.float64)
sig = f @ (W7[349] + W7[322]) + b7[349] + b7[322]
b0, b1 = q0.argmax(1), q1.argmax(1)
A = [2, 4, 5, 7, 9]
x = tr["x_before"][idx].astype(int)
print("sigma band: n | holds A old -> new | new choices | changed")
for lo, hi in ((-999, -10), (-10, 0), (0, 1), (1, 8), (8, 9), (9, 14), (14, 20), (20, 30), (30, 42), (42, 43), (43, 44.5), (44.5, 45.5), (45.5, 50), (50, 51), (51, 53), (53, 54), (54, 999)):
    m = (sig >= lo) & (sig < hi)
    if m.sum() == 0:
        continue
    print(f"  [{lo:6.1f},{hi:6.1f}): n={m.sum():5d} | {np.isin(b0[m], A).mean():.2f} -> {np.isin(b1[m], A).mean():.2f} | "
          + str({ACT[i]: int((b1[m] == i).sum()) for i in range(12) if (b1[m] == i).sum()}) + f" | {int((b0[m] != b1[m]).sum())}")
ch = b0 != b1
print("changed choices:", int(ch.sum()), "of", len(b0))
print("changed by x (<400,<500,<600,<730,<900,<1150,more):", np.histogram(x[ch], bins=[0, 400, 500, 600, 730, 900, 1150, 9000])[0])
print("max |Q change| where sigma < 0:", float(np.abs(q1 - q0)[sig < 0].max()))
