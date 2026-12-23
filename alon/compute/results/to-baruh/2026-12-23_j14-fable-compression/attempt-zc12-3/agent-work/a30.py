import sys, numpy as np
sys.path.insert(0, "work")
from route import *
import make4 as make2
S, C, X, EP = load_frames(make2.CALLS)
w, lms = make2.design(S, C, EP)
act, want, q, h2 = check(w, make2.ZONES, make2.S_END, S, C, verbose=False)
gain = np.array([l["gain"] for l in lms])
for (a, b) in ((1617, 1640), (1640, 1716), (84, 90)):
    m = np.flatnonzero((S >= a) & (S < b) & (act != want))
    print(f"wrong frames with S in [{a},{b}): {len(m)}; calls:", np.unique(EP[m] // 1000, return_counts=True))
    for i in m[:: max(1, len(m) // 6)][:6]:
        v = h2[i, :len(lms)] * gain
        top = np.argsort(-v)[:6]
        print(f"   S={S[i]:.1f} x={X[i]} Q3={q[i,3]:.2f} Q4={q[i,4]:.2f}  votes: " + ", ".join(f"[{lms[k]['lo']:.0f},{lms[k]['hi']:.0f}){lms[k]['lab']}:{v[k]:.2f}" for k in top if v[k] > 0))
