"""Required per-unit boost delta (deficit / S) for R+A vs R+A+B in stuck states, per cluster,
and the normal/intermediate states that a given delta would flip (analytic, no search)."""
import numpy as np
from common import NAMES
from evaltool import data

d = data()
x, ep, step = d["x"], d["ep"], d["step"]
Qb, Hb = d["Qb"], d["Hb"]
mq = Qb.max(1)
cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
U = [322, 349, 367, 379]
S = Hb[:, U].sum(1)
for a in (2, 4):
    print(f"\n=== target {NAMES[a]}: required delta = (maxQ - Q[a]) / S")
    req = (mq - Qb[:, a]) / np.maximum(S, 1e-3)
    for nm, lo, hi in [("all stuck", 0, 5000), ("483-560", 480, 561), ("561-600", 561, 601), ("608-640", 601, 641),
                       ("641-712", 641, 712), ("712-725", 712, 726), ("760-830", 760, 831), ("831-887", 831, 888), ("888-900", 888, 901)]:
        m = (cls == 0) & (x >= lo) & (x < hi)
        r = req[m]
        print(f"  {nm:9s} n={m.sum():5d} required delta p50 {np.percentile(r,50):.3f} p90 {np.percentile(r,90):.3f} p95 {np.percentile(r,95):.3f} p99 {np.percentile(r,99):.3f}")
    # delta covering 95% of all stuck states
    dl = float(np.percentile(req[cls == 0], 95))
    for c, nm in ((1, "inter"), (2, "normal")):
        m = cls == c
        flips = m & (req < dl) & (Qb.argmax(1) != a)
        print(f"  with delta = p95 of stuck ({dl:.3f}): {nm} states whose greedy would become {NAMES[a]}: {flips.sum()} / {m.sum()}"
              f"   (from: {dict((NAMES[k], int(v)) for k, v in enumerate(np.bincount(Qb[flips].argmax(1), minlength=12)) if v)})")
