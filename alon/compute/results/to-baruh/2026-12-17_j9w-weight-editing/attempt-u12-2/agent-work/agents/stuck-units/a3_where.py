"""For each stuck unit: activation distribution by state class, x ranges, top states."""
import numpy as np
from common import load, NAMES

d = load()
H, q, x, ep, step, act, rnd = d["H"], d["q"], d["x"], d["ep"], d["step"], d["act"], d["rnd"]
mq = q.max(1)
cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
cname = ["stuck", "inter", "normal"]
units = [322, 349, 137, 432, 379, 463, 367, 244, 335, 129, 148, 446, 486, 382, 93, 307]
xb = [0, 200, 400, 480, 560, 600, 640, 700, 760, 800, 860, 920, 1200, 3300]
for h in units:
    a = H[:, h]
    print(f"\n##### unit {h}: overall active {np.mean(a > 0):.3f}, max {a.max():.2f}")
    for c in range(3):
        m = cls == c
        v = a[m]
        nz = v[v > 0]
        pct = np.percentile(v, [10, 50, 90, 99]) if len(v) else []
        print(f"  {cname[c]:6s} n={m.sum():5d} active {np.mean(v > 0):.3f}  pcts(10,50,90,99) {np.round(pct, 2)}  max {v.max():.2f}  mean_nz {nz.mean() if len(nz) else 0:.2f}")
    # by x bins (all states): mean activation
    s = []
    for lo, hi in zip(xb[:-1], xb[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum():
            s.append(f"{lo}-{hi}:{a[m].mean():.1f}({np.mean(a[m] > 0):.2f})")
    print("  by x:", " ".join(s))
    # normal states with highest activation
    nm = np.flatnonzero(cls == 2)
    top = nm[np.argsort(-a[nm])[:8]]
    print("  top normal states (ep:step:x:act:maxQ:act_h):", " ".join(f"{ep[i]}:{step[i]}:{x[i]}:{NAMES[act[i]]}:{mq[i]:.0f}:{a[i]:.1f}" for i in top))
    # correlation with maxQ
    print("  corr(act_h, maxQ) all: %.3f" % np.corrcoef(a, mq)[0, 1])

# correlation matrix among stuck units over all states
U = [322, 349, 137, 432, 379, 463, 367, 244, 335, 129]
C = np.corrcoef(H[:, U].T)
print("\ncorrelation among stuck units (all states):")
print("      " + " ".join(f"{u:6d}" for u in U))
for i, u in enumerate(U):
    print(f"{u:5d} " + " ".join(f"{C[i, j]:6.2f}" for j in range(len(U))))
st = cls == 0
C = np.corrcoef(H[st][:, U].T)
print("\ncorrelation among stuck units (stuck states only):")
for i, u in enumerate(U):
    print(f"{u:5d} " + " ".join(f"{C[i, j]:6.2f}" for j in range(len(U))))
