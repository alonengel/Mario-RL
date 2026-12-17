"""Is there a position-independent 'camera static' signal on the ground row?  For each active channel, sum the
row-6 features over columns 0..6 and compare the face groups (pipes 3, 4) and the whole trace (scrolling vs static)."""
import hashlib

import numpy as np

from common import ME, load_call

ACTIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
rows6 = {ch: [ch * 49 + 6 * 7 + c for c in range(7)] for ch in ACTIVE}
G, lab, SCR, X = [], [], [], []
seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    f34 = (face == 3) | (face == 4)
    L = np.full(len(h), "other", object)
    L[f34 & (k == 0)] = "T0"
    L[f34 & (k == 1)] = "T1"
    L[f34 & (k == 2)] = "T2"
    L[f34 & (k >= 3) & (scr == 0) & (h < 6)] = "S"
    L[f34 & (k >= 3) & (scr == 0) & (h >= 8)] = "RF"
    L[((pr == 3) | (pr == 4)) & (h >= 25)] = "PR"
    L[((pre == 3) | (pre == 4)) & (face == 0)] = "AP"
    for i in np.flatnonzero(d["exact"]):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        G.append([d["feat"][i, rows6[ch]].sum() for ch in ACTIVE])
        lab.append(L[i])
        SCR.append(scr[i])
        X.append(d["x_before"][i])
G = np.array(G)
lab = np.array(lab)
SCR = np.array(SCR)
X = np.array(X)
names = ["T0", "T1", "T2", "S", "RF", "PR", "AP"]
print("unique states:", len(lab), {n: int((lab == n).sum()) for n in names})
other = lab == "other"
st_o = other & (SCR == 0)
sc_o = other & (SCR >= 20)
print(f"other states: static {st_o.sum()}, scrolling(>=20px) {sc_o.sum()}")
print(" ch |   T0    T1    T2     S    RF    PR    AP | oth-static oth-scroll | p10/p90 S  p10/p90 PR")
for j, ch in enumerate(ACTIVE):
    mu = [G[lab == n, j].mean() for n in names]
    print(f" {ch:2d} | " + " ".join(f"{m:5.1f}" for m in mu)
          + f" | {G[st_o, j].mean():6.1f} {G[sc_o, j].mean():6.1f} | "
          f"{np.percentile(G[lab == 'S', j], 10):5.1f}/{np.percentile(G[lab == 'S', j], 90):5.1f} "
          f"{np.percentile(G[lab == 'PR', j], 10):5.1f}/{np.percentile(G[lab == 'PR', j], 90):5.1f}")
np.savez(ME / "groundrow.npz", G=G, lab=lab, SCR=SCR, X=X)
