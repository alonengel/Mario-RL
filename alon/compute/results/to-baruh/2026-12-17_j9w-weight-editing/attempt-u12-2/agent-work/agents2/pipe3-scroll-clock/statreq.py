"""For a release unit R = relu(z349 - 9 - kappa*STAT): which static (S) / rise-at-face (RF) states would need the largest
kappa to stay silent, and how would arrivals / approach states fare? STAT = S3 by default.
Usage: statreq.py [kappa] [feature list for STAT, default 2538,2530,1214]"""
import hashlib
import sys

import numpy as np

from common import ME, load_call

kappa = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
feats = [int(f) for f in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2538, 2530, 1214]
pts = []
seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    stat = d["feat"][:, feats].sum(1)
    for i in np.flatnonzero(d["exact"]):
        n = None
        if face[i] in (2, 3, 4):
            n = f"T{k[i]}" if k[i] <= 2 else ("S" if scr[i] == 0 and h[i] < 6 else ("RF" if scr[i] == 0 else "Fm"))
        elif pr[i] > 0:
            n = "PR"
        elif pre[i] > 0:
            n = "AP"
        if n is None:
            continue
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        p = max(face[i], pr[i], pre[i])
        z = T["zc"][i, 349]
        pts.append((n, p, z, stat[i], z - 9 - kappa * stat[i], c, d["episode"][i], d["step"][i], h[i]))
print(f"STAT = sum of {feats}, kappa = {kappa}")
for n in ("S", "RF", "Fm", "T2", "T1", "T0", "AP", "PR"):
    for p in (2, 3, 4):
        v = [t for t in pts if t[0] == n and t[1] == p]
        if not v:
            continue
        r = np.array([t[4] for t in v])
        st = np.array([t[3] for t in v])
        print(f"{n:3s} pipe {p} n={len(v):4d}: STAT p10 {np.percentile(st, 10):5.1f} med {np.median(st):5.1f} | "
              f"R>0 in {100 * (r > 0).mean():5.1f}%  max R {r.max():6.1f}")
print("\nworst static / rise-at-face states (largest R):")
for t in sorted([t for t in pts if t[0] in ("S", "RF", "Fm")], key=lambda t: -t[4])[:15]:
    print(f"  {t[0]:3s} pipe {t[1]} c{t[5]} e{t[6]} st{t[7]} h{t[8]:.0f} z349 {t[2]:5.1f} STAT {t[3]:5.1f} R {t[4]:6.1f}")
