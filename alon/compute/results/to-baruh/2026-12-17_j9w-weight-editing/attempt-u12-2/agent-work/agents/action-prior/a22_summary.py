"""Compact summary numbers: Q spread per category; per-action table of normal-state non-right choices."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
cat = category(q.max(1))
g = ~rnd
M = margin(q)
old = q.argmax(1)
spread = q.max(1) - q.min(1)
for cc in (2, 1, 0):
    mk = g & (cat == cc)
    print(f"{CATN[cc]:13s} Q spread (max-min over 12 actions) p10/p50/p90 = {np.percentile(spread[mk],10):.2f}/{np.median(spread[mk]):.2f}/{np.percentile(spread[mk],90):.2f}")
print("\nnormal (maxQ>40) non-right greedy choices: action, n, phase G/U/D/?, median M, top regions")
mk = g & (cat == 2) & (M > 0)
for a in (0, 5, 6, 7, 8, 9, 10, 11):
    mm = mk & (old == a)
    if mm.sum() == 0:
        continue
    r, cnt = np.unique(reg[mm], return_counts=True)
    o = np.argsort(-cnt)[:3]
    print(f"  {NAMES[a]:6s} n={mm.sum():3d}  " + "/".join(str(int((mm & (phase == p)).sum())) for p in "GUD?") +
          f"  medM={np.median(M[mm]):.2f}  " + ", ".join(f"{r[k]}:{cnt[k]}" for k in o))
# episode-start noops: x<45 and ground
mm = mk & (old == 0) & (x < 45)
print("noop at x<45 (start, standing):", int(mm.sum()))
