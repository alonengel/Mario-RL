"""Do the stuck units respond to a static screen (camera not scrolling)? Mean activation and fraction active by
camera scroll over the last 1 and 3 decisions, split by Q band. Uses the state table's `scroll` (exact in call 0).
Usage: python work/analysis/stuck/s27_scroll.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load  # noqa: E402

D = load(0)
H, Q, z, ep, st = D["H"], D["Q"], D["z"], D["ep"], D["st"]
sc = z["scroll"].astype(float)
# scroll summed over the last 3 decisions (the 4-frame stack spans ~3 decisions of motion)
sc3 = sc.copy()
for k in (1, 2):
    prev = np.roll(sc, k)
    ok = (np.roll(ep, k) == ep) & (np.roll(st, k) == st - k)
    sc3 = sc3 + np.where(ok, prev, 0)
qm = Q.max(1)
xb = D["xb"]
for u in (367, 349, 379, 322):
    print(f"=== unit {u}")
    for lo, hi in [(-99, 5), (5, 20), (20, 50), (50, 999)]:
        m = (qm >= lo) & (qm < hi)
        for name, cond in [("scroll3=0", sc3 == 0), ("scroll3 1-8", (sc3 > 0) & (sc3 <= 8)), ("scroll3>8", sc3 > 8)]:
            mm = m & cond
            if mm.sum() < 5:
                continue
            print(f"   q {lo:4d}-{hi:4d} {name:12s} n {mm.sum():5d} mean {H[mm, u].mean():5.2f} frac>3 {np.mean(H[mm, u] > 3):.2f}")
# normal-q rows with a static camera: where are they?
m = (qm >= 50) & (sc3 == 0)
print(f"rows with qmax>=50 and no scroll in 3 decisions: {m.sum()}; x histogram:",
      np.histogram(xb[m], bins=[0, 100, 300, 500, 700, 900, 4000])[0].tolist(), "mean h367", H[m, 367].mean().round(2), "mean h349", H[m, 349].mean().round(2))
