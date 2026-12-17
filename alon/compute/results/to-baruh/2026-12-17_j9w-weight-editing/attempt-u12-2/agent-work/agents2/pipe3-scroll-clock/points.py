"""List the face-group points (unique states, pipes 2-4) with z349, z463 and d = z349 - z463, sorted by d, to see
whether a release region exists that contains arrivals but no static / rise-at-face / pass-rise states."""
import hashlib

import numpy as np

from common import ME, load_call

pts = []
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    fc = np.load(ME.parents[1] / "cache" / f"feat{c:03d}.npz")
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    for i in np.flatnonzero(fc["exact"]):
        n = None
        if face[i] in (2, 3, 4):
            if k[i] <= 2:
                n = f"T{k[i]}"
            elif scr[i] == 0:
                n = "S" if h[i] < 6 else "RF"
        elif pr[i] in (2, 3, 4) and h[i] >= 25:
            n = "PR"
        elif pre[i] in (2, 3, 4):
            n = "AP"
        if n is None:
            continue
        key = hashlib.md5(d["picture"][fc["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        p = max(face[i], pr[i], pre[i])
        pts.append((T["zc"][i, 349], T["zc"][i, 463], n, p, c, d["episode"][i], d["step"][i], h[i]))
pts.sort(key=lambda t: -(t[0] - t[1]))
print("top 60 by z349 - z463 among states with z349 >= 14:")
k = 0
for t in pts:
    if t[0] < 14:
        continue
    print(f"  d {t[0] - t[1]:6.1f}  z349 {t[0]:5.1f} z463 {t[1]:5.1f}  {t[2]:3s} pipe {t[3]} c{t[4]} e{t[5]} st{t[6]} h{t[7]:.0f}")
    k += 1
    if k >= 60:
        break
