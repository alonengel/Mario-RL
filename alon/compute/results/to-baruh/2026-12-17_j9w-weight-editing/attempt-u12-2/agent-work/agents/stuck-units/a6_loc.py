"""Stuck states by location cluster: greedy actions, margins of R+A / R+A+B, unit activations."""
import numpy as np
from common import load, NAMES

d = load()
H, q, x, ep, step, act, rnd = d["H"], d["q"], d["x"], d["ep"], d["step"], d["act"], d["rnd"]
mq = q.max(1)
stuck = mq < 5
g = q.argmax(1)
U = [349, 322, 367, 432, 379, 137, 463, 244, 335, 129, 148, 446]
locs = [("x<400", 0, 400), ("483-560 (left edge between p1,p2)", 480, 561), ("561-600 (front of pipe2)", 561, 601),
        ("608-640 (on pipe2/left edge)", 601, 641), ("641-712", 641, 712), ("712-725 (front of pipe3)", 712, 726),
        ("800-830 (left edge p3-p4)", 760, 831), ("831-887", 831, 888), ("888-900 (front pipe4)", 888, 901), (">900", 901, 4000)]
for name, lo, hi in locs:
    m = stuck & (x >= lo) & (x < hi)
    if m.sum() == 0:
        continue
    cnt = np.bincount(g[m], minlength=12)
    print(f"\n=== {name}: n={m.sum()}  episodes {sorted(set(ep[m].tolist()))}")
    print("  greedy:", {NAMES[a]: int(cnt[a]) for a in np.argsort(-cnt) if cnt[a]})
    for a in (4, 2, 3):
        marg = mq[m] - q[m, a]
        print(f"  max-Q[{NAMES[a]:5s}] median {np.median(marg):.2f} p90 {np.percentile(marg, 90):.2f} p99 {np.percentile(marg, 99):.2f} max {marg.max():.2f}")
    print("  unit act median:", " ".join(f"{h}:{np.median(H[m, h]):.1f}" for h in U))
    print("  unit act p10   :", " ".join(f"{h}:{np.percentile(H[m, h], 10):.1f}" for h in U))
