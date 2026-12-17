"""Units active in still (stuck) states but quiet in jumps and in running.
python stillunits.py CALLDIR[,CALLDIR...]"""
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
H, S, J, G, Q = [], [], [], [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    ep, act, xb, q = t["episode"], t["action"], t["x_before"], t["q"]
    n = len(ep)
    same = np.r_[False, ep[1:] == ep[:-1]]
    still = same & np.r_[False, xb[1:] == xb[:-1]]
    # in a jump: within 1..10 decisions after an A press that followed a non-A action, A held since
    jump = np.zeros(n, bool)
    for s in range(1, n):
        if same[s] and HAS_A[act[s]] and not HAS_A[act[s - 1]]:
            for j in range(s + 1, min(n, s + 11)):
                if ep[j] != ep[s] or not HAS_A[act[j - 1]]:
                    break
                jump[j] = True
    run = np.zeros(n, bool)
    run[:-1] = same[1:] & (xb[1:] - xb[:-1] >= 8) & ~jump[:-1]
    H.append(t["hidden"].astype(np.float32)); S.append(still); J.append(jump & ~still); G.append(run); Q.append(q.max(1))
H, S, J, G, Q = map(np.concatenate, (H, S, J, G, Q))
print("still", S.sum(), "jump", J.sum(), "run", G.sum())
alive = np.flatnonzero(H.max(0) > 0)
ms, mj, mg = H[S].mean(0), H[J].mean(0), H[G].mean(0)
fs = (H[S] > 0).mean(0)
pj = np.percentile(H[J], 95, axis=0)
pg = np.percentile(H[G], 95, axis=0)
score = ms - np.maximum(pj, pg)
o = alive[np.argsort(-score[alive])][:15]
print("unit   still: mean act%  | jump: mean p95 | run: mean p95 | corr with Qbest")
for h in o:
    c = np.corrcoef(H[:, h], Q)[0, 1]
    print(f"h{h:3d}   {ms[h]:6.1f} {fs[h]:5.0%} | {mj[h]:5.1f} {pj[h]:5.1f} | {mg[h]:5.1f} {pg[h]:5.1f} | {c:5.2f}")
