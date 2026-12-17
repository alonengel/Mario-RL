import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, path = sys.argv[1], sys.argv[2]; qlo, qhi = float(sys.argv[3]), float(sys.argv[4])
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz")); w1 = dict(np.load(path))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F); Q1, _ = head(w1, F)
a0, a1 = Q0.argmax(1), Q1.argmax(1)
HOLD = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
mq = Q0.max(1); ep, st, x = t["episode"], t["step"], t["x_before"]
m = ok & (mq >= qlo) & (mq < qhi) & HOLD[a0] & ~HOLD[a1]
for i in np.flatnonzero(m):
    nxt = [f"{mq[j]:.0f}" for j in range(i - 2, i + 4) if j < len(ep) and ep[j] == ep[i]]
    print(f"ep {ep[i]:2d} step {st[i]:4d} x={x[i]:4d} S={S[i]:5.1f} old={NAMES[a0[i]]} new={NAMES[a1[i]]}  maxQ around: {' '.join(nxt)}")
