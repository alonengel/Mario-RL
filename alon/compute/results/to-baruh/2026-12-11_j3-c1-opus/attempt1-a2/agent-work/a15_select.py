import numpy as np
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
x = t["x_before"]; feet = np.load("work/feet_000.npy")
ground = feet >= 70; air = feet <= 67
def m(c): return H[c].mean(0) if c.sum() else np.zeros(512)
GE = ground & (x >= 1015) & (x <= 1045)     # on ground, pit far (too early to jump)
GL = ground & (x >= 1050) & (x <= 1100)     # on ground, pit near (good to jump)
AE = air & (x >= 1030) & (x <= 1110)        # in the air over the pit approach
G2E = ground & (x >= 1295) & (x <= 1325)    # pit 2, too early
G2L = ground & (x >= 1330) & (x <= 1372)    # pit 2, good
A2 = air & (x >= 1320) & (x <= 1400)
print("counts", GE.sum(), GL.sum(), AE.sum(), G2E.sum(), G2L.sum(), A2.sum())
mGE, mGL, mAE, mG2E, mG2L, mA2 = map(m, (GE, GL, AE, G2E, G2L, A2))
score = mGE - np.maximum(mAE, mGL)
o = np.argsort(score)[::-1]
print("unit   d     gnd-early gnd-late  air  | pit2: gnd-early gnd-late air | overall mean")
for u in o[:20]:
    print(f"{u:4d} {d[u]:+5.2f}   {mGE[u]:5.2f}    {mGL[u]:5.2f}  {mAE[u]:5.2f} |      {mG2E[u]:5.2f}    {mG2L[u]:5.2f}  {mA2[u]:5.2f} | {H[:,u].mean():5.2f}")
