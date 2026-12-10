"""Which frozen conv features respond to a Goomba on the floor ahead of Mario, and at which screen column?
Statistics on the recorded decisions of calls 0 and 1. Goomba columns come from the pictures (work/goomba.py).
usage: c3_goombafeat.py CLO CHI [ntop]   (rank features by response when the nearest Goomba is in columns CLO..CHI)"""
import sys

import numpy as np

sys.path.insert(0, "work")
from goomba import find_goombas  # noqa: E402

np.set_printoptions(linewidth=250, precision=2, suppress=True)
clo, chi = float(sys.argv[1]), float(sys.argv[2])
ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 20
Fs, gcol, ng = [], [], []
for call in (0, 1):
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    z = np.load(f"work/feat_{call:03d}.npz")
    v = z["valid"]
    Fs.append(z["feat"][v].astype(np.float32))
    for p in t["picture"][v]:
        g = [c for c in find_goombas(p) if c >= 44]   # Goombas ahead of Mario
        gcol.append(min(g) if g else -1.0)
        ng.append(len(g))
F, gcol, ng = np.concatenate(Fs), np.array(gcol), np.array(ng)
np.savez("work/goomba_cols.npz", gcol=gcol, ng=ng)
none = gcol < 0
inr = (gcol >= clo) & (gcol <= chi)
print(f"decisions {len(gcol)}, with a Goomba ahead {int((~none).sum())}, nearest in columns [{clo},{chi}]: {int(inr.sum())}")
m_in, lo_in = F[inr].mean(0), np.percentile(F[inr], 20, axis=0)
m_none, p99 = F[none].mean(0), np.percentile(F[none], 99, axis=0)
score = lo_in - p99 - 2 * m_none + 0.3 * m_in
edges = np.arange(44, 86, 4)
print("columns of the nearest Goomba, bins:", [f"{a}-{a + 4}" for a in edges[:-1]])
print("feature (ch,r,c)  no Goomba: mean 99% | mean per bin")
for f in np.argsort(-score)[:ntop]:
    prof = [F[(gcol >= a) & (gcol < a + 4), f].mean() for a in edges[:-1]]
    print(f"{f:5d} ({f // 49:2d},{(f % 49) // 7},{f % 7}) {m_none[f]:6.3f} {p99[f]:5.2f} | " + " ".join(f"{v:5.2f}" for v in prof))
