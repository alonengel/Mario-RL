"""Rank alive hidden units (sd > 1 in the face groups) by how well their pre-activation separates the groups."""
import numpy as np

from common import ME

d = np.load(ME / "unitstats.npz", allow_pickle=True)
Z, lab = d["Z"], d["lab"]
names = ["T0", "T1", "T2", "S", "RF", "PR", "AP"]
sd = Z.std(0)
ok = np.flatnonzero(sd > 1.0)
print("units with sd>1:", len(ok))
mu = {n: Z[lab == n].mean(0) for n in names}
p10 = {n: np.percentile(Z[lab == n], 10, axis=0) for n in names}
p90 = {n: np.percentile(Z[lab == n], 90, axis=0) for n in names}


def show(title, score):
    print(title)
    print(" unit |   T0    T1    T2     S    RF    PR    AP (means)| score")
    for u in ok[np.argsort(-score[ok])][:14]:
        print(f" {u:4d} | " + " ".join(f"{mu[n][u]:5.1f}" for n in names) + f" | {score[u]:6.2f}")


show("high T0,T1 vs low S,RF", (np.minimum(p10["T0"], p10["T1"]) - np.maximum(p90["S"], p90["RF"])) / sd)
show("high S,RF vs low T0,T1", (np.minimum(p10["S"], p10["RF"]) - np.maximum(p90["T0"], p90["T1"])) / sd)
show("high T0,AP vs low PR", (np.minimum(p10["T0"], p10["AP"]) - p90["PR"]) / sd)
show("low T0,AP vs high PR", (p10["PR"] - np.maximum(p90["T0"], p90["AP"])) / sd)
show("high T0 vs low S,RF,PR", (p10["T0"] - np.maximum.reduce([p90["S"], p90["RF"], p90["PR"]])) / sd)
