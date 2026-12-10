"""Conv features vs the screen column of the nearest Goomba ahead (calls 0 and 1). Statistics only.
Ranks features of the two bottom rows by (mean when the nearest Goomba is in columns CLO..CHI) minus
(mean when no Goomba is seen), and prints the profile over Goomba columns plus the level without Goomba.
usage: c5_goombafeat2.py CLO CHI [ntop]"""
import sys

import numpy as np

clo, chi = float(sys.argv[1]), float(sys.argv[2])
ntop = int(sys.argv[3]) if len(sys.argv) > 3 else 25
Fs = []
for call in (0, 1):
    z = np.load(f"work/feat_{call:03d}.npz")
    Fs.append(z["feat"][z["valid"]].astype(np.float32))
F = np.concatenate(Fs)
g = np.load("work/goomba_cols.npz")
gcol = g["gcol"]
none = gcol < 0
inr = (gcol >= clo) & (gcol <= chi)
m_in, m_none = F[inr].mean(0), F[none].mean(0)
frac_in = (F[inr] > 0.1).mean(0)
frac_none = (F[none] > 0.1).mean(0)
rows = (np.arange(3136) % 49) // 7
score = np.where(rows >= 5, frac_in - 3 * frac_none, -9)
edges = np.arange(44, 86, 4)
print(f"nearest Goomba in [{clo},{chi}]: {int(inr.sum())} decisions; no Goomba: {int(none.sum())}")
print("bins of the Goomba column:", [f"{a}" for a in edges[:-1]])
print("feature (ch,r,c)  share>0.1: in range / no Goomba | mean no Goomba | mean per bin")
for f in np.argsort(-score)[:ntop]:
    prof = [F[(gcol >= a) & (gcol < a + 4), f].mean() for a in edges[:-1]]
    print(f"{f:5d} ({f // 49:2d},{(f % 49) // 7},{f % 7})  {frac_in[f]:.2f} / {frac_none[f]:.3f} | {m_none[f]:5.3f} | " + " ".join(f"{v:5.2f}" for v in prof))
