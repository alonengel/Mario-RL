"""Features specific to the first decisions after arrival (T0/T1) compared with every 'must not fire' group
(PR pass rises, S static, RF rise at face, AP approach), unique states, pipes 3/4 pooled, corrected camera labels."""
import hashlib

import numpy as np

from common import ME, load_call

F, lab = [], []
seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    f34 = (face == 3) | (face == 4)
    L = np.full(len(h), "", object)
    L[f34 & (k == 0)] = "T0"
    L[f34 & (k == 1)] = "T1"
    L[f34 & (k == 2)] = "T2"
    L[f34 & (k >= 3) & (scr == 0) & (h < 6)] = "S"
    L[f34 & (k >= 3) & (scr == 0) & (h >= 8)] = "RF"
    L[((pr == 3) | (pr == 4)) & (h >= 25)] = "PR"
    L[((pre == 3) | (pre == 4)) & (face == 0)] = "AP"
    for i in np.flatnonzero((L != "") & d["exact"]):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        F.append(d["feat"][i])
        lab.append(L[i])
F = np.array(F)
lab = np.array(lab)
names = ["T0", "T1", "T2", "S", "RF", "PR", "AP"]
P = {n: np.percentile(F[lab == n], [10, 50, 90], axis=0) for n in names}
# T0 p10 vs p90 of each must-not group
for tgt, bad in (("T0", ["S", "RF", "PR"]), ("T1", ["S", "RF", "PR"]), ("T0", ["S", "RF"])):
    gap = P[tgt][0] - np.maximum.reduce([P[b][2] for b in bad])
    order = np.argsort(-gap)[:12]
    print(f"\n{tgt} p10 minus max p90 of {bad}:")
    print(" feat ch r c |  " + "  ".join(f"{n:>5s}" for n in names) + "  (medians) | gap")
    for f in order:
        ch, rem = divmod(f, 49)
        r, cc = divmod(rem, 7)
        print(f" {f:4d} {ch:2d} {r} {cc} | " + " ".join(f"{P[n][1][f]:6.2f}" for n in names) + f" | {gap[f]:5.2f}")
