"""Hidden-unit selectivity for situations defined by x ranges (using recorded hidden activations).
python select.py CALLDIR[,CALLDIR...]"""
import sys

import numpy as np

H, X, PREVMAX = [], [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    ep, xb = t["episode"], t["x_before"]
    pm = np.zeros(len(ep), int)  # max x before this decision in the episode
    for e in np.unique(ep):
        m = np.flatnonzero(ep == e)
        acc = np.maximum.accumulate(xb[m])
        pm[m] = np.concatenate([[0], acc[:-1]])
    H.append(t["hidden"].astype(np.float32))
    X.append(xb)
    PREVMAX.append(pm)
H, X, PM = np.concatenate(H), np.concatenate(X), np.concatenate(PREVMAX)
sets = {
    "top4": (X >= 912) & (X <= 928) & (PM >= 899),
    "face4": (X >= 880) & (X <= 911),
    "top3": (X >= 736) & (X <= 760),
    "face3": (X >= 700) & (X <= 735),
}
other = ~np.any(np.stack(list(sets.values())), axis=0)
sets["other"] = other
for k, m in sets.items():
    print(k, int(m.sum()))
alive = np.flatnonzero(H.max(0) > 0)
mt = H[sets["top4"]].mean(0)
rest = ~sets["top4"]
score = mt - np.percentile(H[rest], 99, axis=0)
o = alive[np.argsort(-score[alive])][:15]
print("unit   mean(top4) min(top4) | mean/p99/max face4 | mean/p99/max top3 | mean/p99/max other")
for h in o:
    s = f"h{h:3d}  {mt[h]:6.1f} {H[sets['top4'], h].min():6.1f} |"
    for k in ("face4", "top3", "other"):
        v = H[sets[k], h]
        s += f" {v.mean():5.1f}/{np.percentile(v, 99):5.1f}/{v.max():5.1f} |"
    print(s)
