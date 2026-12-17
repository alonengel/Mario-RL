"""Decompose Q differences in stuck states into per-unit contributions."""
import numpy as np
from common import load, NAMES

np.set_printoptions(precision=3, suppress=True, linewidth=180)
d = load()
H, q, x, ep, step, act, rnd = d["H"], d["q"], d["x"], d["ep"], d["step"], d["act"], d["rnd"]
w = d["w"]
W9, b9 = w["9.weight"], w["9.bias"]
mq = q.max(1)
stuck = mq < 5
inter = (mq >= 5) & (mq <= 40)
normal = mq > 40
g = q.argmax(1)

for name, m in (("stuck", stuck), ("inter", inter), ("normal", normal)):
    print(f"\n=== {name}: n={m.sum()}")
    print("mean Q:", " ".join(f"{NAMES[a]}={q[m, a].mean():.2f}" for a in range(12)))
    cnt = np.bincount(g[m], minlength=12)
    print("greedy counts:", {NAMES[a]: int(cnt[a]) for a in range(12) if cnt[a]})
    # margin of R+A+B, R+A, R+B to max
    for a in (4, 2, 3, 1):
        marg = mq[m] - q[m, a]
        print(f"  max-Q[{NAMES[a]}]: mean {marg.mean():.3f} median {np.median(marg):.3f} p90 {np.percentile(marg, 90):.3f} p99 {np.percentile(marg, 99):.3f} max {marg.max():.3f}  frac==0 {(marg == 0).mean():.3f}")

# per-unit contributions in stuck states to Q[4]-Q[a] for the most common greedy competitors
Hs = H[stuck]
alive = np.flatnonzero((H > 0).any(0))
print("\nmean stuck activation of alive units with big contributions:")
for a2 in (5, 9, 11, 7, 2, 3, 0):
    dw = W9[4] - W9[a2]
    contrib = Hs[:, alive] * dw[alive]  # (n, alive)
    mc = contrib.mean(0)
    order = np.argsort(mc)
    tot = mc.sum()
    print(f"\nQ[R+A+B]-Q[{NAMES[a2]}] stuck: hidden total {tot:.3f}  bias {b9[4]-b9[a2]:.3f}")
    print("   most negative:", ", ".join(f"{alive[i]}:{mc[i]:.3f}" for i in order[:10]))
    print("   most positive:", ", ".join(f"{alive[i]}:{mc[i]:.3f}" for i in order[::-1][:8]))

# full W9 rows for the stuck units
units = [148, 446, 322, 349, 137, 432, 379, 463, 367, 244, 335, 129, 486]
print("\nW9 columns of stuck units (rows=actions):")
print("unit  " + " ".join(f"{n:>7s}" for n in NAMES))
for h in units:
    print(f"{h:4d}  " + " ".join(f"{W9[a, h]:7.3f}" for a in range(12)))
print("b9    " + " ".join(f"{b9[a]:7.3f}" for a in range(12)))
# W9 relative to mean over actions
print("\nW9 columns minus mean over actions:")
for h in units:
    r = W9[:, h] - W9[:, h].mean()
    print(f"{h:4d}  " + " ".join(f"{r[a]:7.3f}" for a in range(12)))
