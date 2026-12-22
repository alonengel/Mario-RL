"""Hidden units vs. distance of the next pit ahead (Mario on the ground in row 10), both traces pooled."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=1, suppress=True)
Hs, ds, qs = [], [], []
for call in (0, 1):
    t, r = load_trace(call)
    d = describe_all(t)
    keep = (t["step"] < 400) & (d["mr"] >= 0)
    Hs.append(t["hidden"][keep]); ds.append({k: v[keep] for k, v in d.items()}); qs.append(t["q"][keep])
H = np.concatenate(Hs); d = {k: np.concatenate([x[k] for x in ds]) for k in ds[0]}
w = load_w(); W8 = w["8.weight"]
J = [2, 4, 5, 7, 9]; NJ = [0, 1, 3, 6, 8, 10, 11]
cj = W8[J].mean(0) - W8[NJ].mean(0)
g10 = d["ground"] & (d["mr"] == 10)
air = ~d["ground"]
bins = [1, 2, 3, 4, 5, 6, 7, 8]
def prof(mask):
    return np.stack([H[mask & (d["pit_dx"] == b)].mean(0) for b in bins] + [H[mask & (d["pit_dx"] > 8)].mean(0)], 1)
Pg = prof(g10); Pa = prof(air)
print("ground row 10: n per pit distance 1..8, none:", [int((g10 & (d["pit_dx"] == b)).sum()) for b in bins], int((g10 & (d["pit_dx"] > 8)).sum()))
print("air: n per pit distance:", [int((air & (d["pit_dx"] == b)).sum()) for b in bins], int((air & (d["pit_dx"] > 8)).sum()))
score = Pg[:, :8].max(1) - Pg[:, 8]
o = np.argsort(-score)[:30]
print("\nunit  cj   | ground: mean activation at pit dx = 1 2 3 4 5 6 7 8 | none || air: 1..8 | none")
for u in o:
    print(f"{u:4d} {cj[u]:+.2f} | " + " ".join(f"{v:5.1f}" for v in Pg[u, :8]) + f" | {Pg[u, 8]:5.1f} || " + " ".join(f"{v:5.1f}" for v in Pa[u, :8]) + f" | {Pa[u, 8]:5.1f}")
