"""Pre-activation sum P of units 322,349,367,379 (before ReLU) as a stuck detector, vs ReLU sum S."""
import numpy as np
from common import NAMES
from evaltool import data

d = data()
w = d["w"]
F = d["F"]
x, ep, step = d["x"], d["ep"], d["step"]
Qb = d["Qb"]
mq = Qb.max(1)
cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
U = [322, 349, 367, 379]
pre = F @ w["7.weight"][U].T + w["7.bias"][U]
P = pre.sum(1)
S = np.maximum(pre, 0).sum(1)
for c, nm in enumerate(["stuck", "inter", "normal"]):
    m = cls == c
    print(f"{nm:7s} P: p1 {np.percentile(P[m],1):7.1f} p10 {np.percentile(P[m],10):7.1f} med {np.median(P[m]):7.1f} p90 {np.percentile(P[m],90):7.1f} "
          f"p99 {np.percentile(P[m],99):7.1f} max {P[m].max():7.1f} | S: p1 {np.percentile(S[m],1):6.1f} med {np.median(S[m]):6.1f} p99 {np.percentile(S[m],99):6.1f} max {S[m].max():6.1f}")
nm_ = np.flatnonzero(cls == 2)
print("normal states with largest P:")
for i in nm_[np.argsort(-P[nm_])][:15]:
    print(f"  ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} P {P[i]:6.1f} S {S[i]:6.1f} maxQ {mq[i]:6.1f} pre {np.round(pre[i], 1)}")
for e, s in [(1, 63), (24, 281), (24, 282), (26, 210), (6, 104), (9, 64), (12, 78), (14, 60)]:
    i = np.flatnonzero((ep == e) & (step == s))[0]
    print(f"  ep {e} step {s} x {x[i]} P {P[i]:.1f} S {S[i]:.1f} pre {np.round(pre[i], 1)} maxQ {mq[i]:.1f}")
# stuck clusters
for nm, lo, hi in [("483-560", 480, 561), ("561-600", 561, 601), ("608-640", 601, 641), ("641-712", 641, 712),
                   ("712-725", 712, 726), ("760-830", 760, 831), ("831-887", 831, 888), ("888-900", 888, 901)]:
    m = (cls == 0) & (x >= lo) & (x < hi)
    print(f"  stuck {nm:8s} P p1 {np.percentile(P[m],1):6.1f} p10 {np.percentile(P[m],10):6.1f} med {np.median(P[m]):6.1f}")
