"""Which existing hidden units are selectively active in an x-window (on the ground)?"""
import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
calls = [int(c) for c in sys.argv[1].split(",")]; x0 = int(sys.argv[2]); x1 = int(sys.argv[3])
Hs, xs = [], []
for call in calls:
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    Hs.append(t["hidden"].astype(np.float32)); xs.append(t["x_before"])
H = np.concatenate(Hs); xb = np.concatenate(xs)
w = dict(np.load("base.npz")); dW = w["9.weight"][1] - w["9.weight"][0]
inw = (xb >= x0) & (xb <= x1); out = (xb < x0 - 80) | (xb > x1 + 80)
mi = H[inw].mean(0); mo = H[out].mean(0); q95o = np.quantile(H[out], 0.95, axis=0); q10i = np.quantile(H[inw], 0.10, axis=0); q99o = np.quantile(H[out], 0.99, axis=0)
score = (q10i - q95o)
print("frames in", inw.sum(), "out", out.sum())
for h in np.argsort(-score)[:15]:
    print(f"unit {h:3d} diff {dW[h]:+.3f} | in-window mean {mi[h]:.2f} q10 {q10i[h]:.2f} | outside mean {mo[h]:.2f} q95 {q95o[h]:.2f} q99 {q99o[h]:.2f} frac>q10in {np.mean(H[out, h] > q10i[h]):.3f}")
