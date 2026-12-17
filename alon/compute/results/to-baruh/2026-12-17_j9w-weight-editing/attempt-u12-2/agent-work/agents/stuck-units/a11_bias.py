"""Why not 9.bias: how many normal/intermediate states would flip to R+A for a uniform +b on Q[R+A]
(b = the boost V1 gives in the main stuck clusters, ~2)."""
import numpy as np
from evaltool import data

d = data()
Qb = d["Qb"]
mq = Qb.max(1)
cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
deficit = mq - Qb[:, 2]
for b in (1.0, 2.0):
    for c, nm in enumerate(["stuck", "inter", "normal"]):
        m = cls == c
        print(f"bias +{b} on R+A: {nm} states flipped to R+A: {((deficit[m] < b) & (deficit[m] > 0)).sum()} / {m.sum()}")
