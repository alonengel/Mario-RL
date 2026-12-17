"""Pre-activations of the alive hidden units (current net) in the pipe-face situation groups (pipes 3, 4 pooled;
unique pictures only). Looks for units that separate early transition (T0,T1) from static (S, RF) and from run-up pass
rises (PR)."""
import hashlib

import numpy as np

from common import ME, load_call

Z, lab = [], []
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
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
    for i in np.flatnonzero(L != ""):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes() if "idx" in d else d["picture"][i].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        Z.append(T["zc"][i])
        lab.append(L[i])
Z = np.array(Z)
lab = np.array(lab)
names = ["T0", "T1", "T2", "S", "RF", "PR", "AP"]
print({n: int((lab == n).sum()) for n in names})
alive = np.flatnonzero((Z > 0).any(0))
print("units with z>0 somewhere in these groups:", len(alive))
mu = {n: Z[lab == n].mean(0) for n in names}
lo = {n: np.percentile(Z[lab == n], 10, axis=0) for n in names}
hi = {n: np.percentile(Z[lab == n], 90, axis=0) for n in names}
# separation T01 vs static (S,RF): p10 of T0/T1 minus p90 of S/RF
sep_static = np.minimum(lo["T0"], lo["T1"]) - np.maximum(hi["S"], hi["RF"])
sep_pr = np.minimum(lo["T0"], lo["T1"]) - hi["PR"]
print("\nunits: high in T0&T1, low in S&RF (sorted by p10(T0,T1) - p90(S,RF))")
print(" unit |   T0    T1    T2     S    RF    PR    AP (means) | sepS  sepPR")
for u in np.argsort(-sep_static)[:15]:
    print(f" {u:4d} | " + " ".join(f"{mu[n][u]:5.1f}" for n in names) + f" | {sep_static[u]:5.1f} {sep_pr[u]:5.1f}")
sep2 = np.minimum(lo["S"], lo["RF"]) - np.maximum(hi["T0"], hi["T1"])
print("\nunits: high in S&RF, low in T0&T1")
for u in np.argsort(-sep2)[:15]:
    print(f" {u:4d} | " + " ".join(f"{mu[n][u]:5.1f}" for n in names) + f" | {sep2[u]:5.1f}")
sep3 = np.minimum(lo["T0"], lo["AP"]) - hi["PR"]
print("\nunits: high in T0&AP, low in PR")
for u in np.argsort(-sep3)[:15]:
    print(f" {u:4d} | " + " ".join(f"{mu[n][u]:5.1f}" for n in names) + f" | {sep3[u]:5.1f}")
np.savez(ME / "unitstats.npz", Z=Z, lab=lab)
