"""Rank hidden units by how specifically they fire on a target set of decisions vs. the rest of the level."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load, d
t = load("000")
bot = np.load("<packet>/work/bottom_000.npy")
x = t["x_before"]; h = t["h"]; nr = ~t["random"].astype(bool)
ground = bot >= 70
T = nr & ground & (x >= 1000) & (x <= 1040)                    # far from pit 1, on the ground
G = nr & ground & (x >= 1045) & (x <= 1100)                    # good take-off zone of pit 1
E = nr & ~((x >= 960) & (x <= 1150))                           # everything outside pit 1
print("sizes T G E:", T.sum(), G.sum(), E.sum())
mT, mG, mE = h[T].mean(0), h[G].mean(0), h[E].mean(0)
fE = (h[E] > 0.5).mean(0)
score = mT / (mE + 0.3 * mG + 0.2)
order = np.argsort(-score)
print("unit  dW9    meanT  meanG  meanE  fracE>0.5")
for u in order[:20]:
    print(f"{u:4d} {d[u]:+.3f}  {mT[u]:5.2f}  {mG[u]:5.2f}  {mE[u]:5.2f}  {fE[u]:.3f}")
dead = np.flatnonzero(h.max(0) == 0)
print("dead units (never active in baseline trace):", len(dead), dead.tolist())
