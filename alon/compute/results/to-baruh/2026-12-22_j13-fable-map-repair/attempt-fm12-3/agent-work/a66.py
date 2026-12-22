"""Hidden units vs distance of the next wall ahead (Mario standing/running on the ground, row 10, no enemy within 4):
which units make the network jump 2-3 tiles before a wall?  Pool of calls 3-5 (recorded hidden activations)."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=1, suppress=True)
Hs, Ds, Qs = [], [], []
for call in (3, 4, 5):
    t, r = load_trace(call); d = describe_all(t)
    keep = (t["step"] < 450) & (d["mr"] == 10) & d["ground"]
    Hs.append(t["hidden"][keep]); Ds.append({k: v[keep] for k, v in d.items()}); Qs.append(t["q"][keep])
H = np.concatenate(Hs); d = {k: np.concatenate([x[k] for x in Ds]) for k in Ds[0]}; Q = np.concatenate(Qs)
w = load_w(); W8 = w["8.weight"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
cj = W8[J].mean(0) - W8[NJ].mean(0)
base = (d["e_dx"] > 4) & (d["pit_dx"] > 4) & (d["mc"] >= 7) & (d["mc"] <= 8)
bins = {"1": d["wall_dx"] == 1, "2": d["wall_dx"] == 2, "3": d["wall_dx"] == 3, "4": d["wall_dx"] == 4, "5-6": (d["wall_dx"] >= 5) & (d["wall_dx"] <= 6), "none": d["wall_dx"] > 8}
print("n per wall distance:", {k: int((base & m).sum()) for k, m in bins.items()})
g = Q.argmax(1)
print("P(greedy has A) per wall distance:", {k: round(float(np.isin(g[base & m], J).mean()), 2) for k, m in bins.items()})
# wall height
for hname, hm in (("wall height 1-2", d["wall_h"] <= 2), ("wall height >=3", d["wall_h"] >= 3)):
    print(hname, "P(A):", {k: (round(float(np.isin(g[base & m & hm], J).mean()), 2), int((base & m & hm).sum())) for k, m in bins.items() if k != "none"})
P = np.stack([H[base & m].mean(0) for m in bins.values()], 1)
contrib = P * cj[:, None]
score = np.abs(contrib[:, 1:3]).max(1)
o = np.argsort(-score)[:28]
print("\nunit   cj  | mean activation at wall dx 1, 2, 3, 4, 5-6, none | contribution to jump contrast at dx 1, 2, 3, none")
for u in o:
    print(f"{u:4d} {cj[u]:+.2f} | " + " ".join(f"{v:5.1f}" for v in P[u]) + " | " + " ".join(f"{contrib[u, i]:+5.1f}" for i in (0, 1, 2, 5)))
