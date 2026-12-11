import numpy as np
w = dict(np.load("work/step1.npz")); wb = dict(np.load("base.npz"))
t = dict(np.load("log/calls/003/trace.npz")); z = np.load("work/feats_003.npz")
idx = z["idx"]; Fe = z["F"].astype(np.float32); F4 = Fe.reshape(-1, 64, 7, 7)
pos = {i: k for k, i in enumerate(idx)}
x = t["x_before"]; ep = t["episode"]
def dq_of(ww, k):
    h = np.maximum(Fe[k] @ ww["7.weight"].T + ww["7.bias"], 0); q = h @ ww["9.weight"].T + ww["9.bias"]; return q[1] - q[0], h
for e, xs in ((1, (1312, 1319, 1326, 1333)), (11, (1313, 1320, 1327, 1334)), (24, (1315, 1322, 1329)), (4, (1319, 1326, 1333)), (7, (1316, 1323, 1330))):
    for xx in xs:
        i = np.flatnonzero((ep == e) & (x == xx))[0]; k = pos[i]
        dqn, h = dq_of(w, k); dqb, _ = dq_of(wb, k)
        c = F4[k, 40, 6]
        print(f"ep {e:2d} x {xx} D={1422-xx:3d}: base dq {dqb:+5.2f} new {dqn:+5.2f} | A {h[59]:.2f} B {h[76]:.2f} | c4 {c[4]:.2f} c5 {c[5]:.2f} c6 {c[6]:.2f}")
