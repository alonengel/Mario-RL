import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
from lib import *
POINTS = [(20.25, 0), (20.75, -3), (23.0, -3), (23.5, 10), (25.5, 10), (26, -3), (28, -3), (28.5, 10),
          (30.5, 10), (31, -3), (33, -3), (33.5, 10), (35.5, 10), (36, -3), (38, -3), (38.5, 10)]
SP = [254, 43, 482, 503, 496, 220, 319, 500, 311, 450, 266, 138, 435, 504, 151, 390]
w = load("log/steps/02/network.npz")
w, kinks = pwl_on_unit(w, SP, POINTS, src=349, action=4)
save(w, "work/try3.npz")
print("kinks", [(a, round(b, 1)) for a, b in kinks])
# offline check on the step-2 trace
T = Trace(2); Y = np.load("work/y_002.npy"); r = Y[:, 0]
dy = np.zeros(T.n, int); dy[1:] = r[1:] - r[:-1]
feats = np.load("work/feats_002.npy").astype(np.float32)
w0 = dict(np.load("log/calls/002/weights.npz"))
full = T.full; idx = np.flatnonzero(full)
def q(ww):
    h = np.maximum(feats[full] @ ww["7.weight"].T + ww["7.bias"], 0); return h @ ww["9.weight"].T + ww["9.bias"]
q0 = q(w0); q1 = q(w); a0 = q0.argmax(1); a1 = q1.argmax(1); V = q0.max(1)
print("decisions changed:", int((a0 != a1).sum()), "of", len(a0), "| with V>=40:", int(((a0 != a1) & (V >= 40)).sum()))
for xb in (434, 594, 722, 898):
    for name, cond in (("ground", (r == 66) & (dy == 0)), ("rising", dy <= -2)):
        m = full & (np.abs(T.x.astype(int) - xb) <= 1) & (T.h[:, 349] > 3) & (r >= 0) & cond
        jj = np.flatnonzero(m[idx])
        if len(jj): print(f"x={xb} {name:7s} n={len(jj):4d} old (3,4) {np.bincount(a0[jj], minlength=12)[[3, 4]]} new (3,4) {np.bincount(a1[jj], minlength=12)[[3, 4]]}")
for ep, x0 in ((19, 722), (13, 722), (1, 722), (7, 722), (16, 722), (18, 898), (6, 594), (22, 594), (10, 594)):
    sel = [j for j in range(len(idx)) if T.ep[idx[j]] == ep and abs(int(T.x[idx[j]]) - x0) <= 1 and T.h[idx[j], 349] > 3]
    print(f"ep {ep} x={x0}: old " + "".join(f"{a:x}" for a in a0[sel][:40]) + "  new " + "".join(f"{a:x}" for a in a1[sel][:40]))
