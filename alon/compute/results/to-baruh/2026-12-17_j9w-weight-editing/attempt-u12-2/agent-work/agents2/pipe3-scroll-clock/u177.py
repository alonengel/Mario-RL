"""How often does unit 177 (step 1) fire, by situation (unique states, traces 000-002, current net)?"""
import hashlib

import numpy as np

from common import ME, load_call

rows = []
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    fc = np.load(ME.parents[1] / "cache" / f"feat{c:03d}.npz")
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    x = d["x_before"]
    for i in np.flatnonzero(fc["exact"]):
        key = hashlib.md5(d["picture"][fc["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        p = max(face[i], pr[i], pre[i])
        if face[i] > 0:
            n = f"T{k[i]}" if k[i] <= 2 else ("S" if scr[i] == 0 and h[i] < 6 else ("RF" if scr[i] == 0 else "Fmove"))
        elif pr[i] > 0:
            n = "PR" if h[i] >= 25 else "PRlow"
        elif pre[i] > 0:
            n = "AP"
        else:
            n = "normal" if T["qc"][i].max() > 40 else "other"
        rows.append((n, p, T["hc"][i, 177], x[i], h[i]))
names = ["AP", "T0", "T1", "T2", "S", "RF", "Fmove", "PR", "PRlow", "normal", "other"]
for p in (2, 3, 4, 0):
    for n in names:
        v = np.array([r[2] for r in rows if r[0] == n and r[1] == p])
        if len(v) == 0:
            continue
        print(f"pipe {p} {n:6s} n={len(v):5d} h177>0: {100 * (v > 0).mean():5.1f}%  mean {v.mean():5.2f}  "
              f"max {v.max():5.1f}")
# approach states: by x bin before pipe-3 face, on ground vs air
print("\nstates with x in 690..721 that are not face states, by height class (pipe-3 region):")
for lo, hi in ((690, 700), (700, 710), (710, 722)):
    for hc_lo, hc_hi, nm in ((-10, 10, "ground"), (10, 40, "low air"), (40, 200, "high air")):
        v = np.array([r[2] for r in rows if r[0] in ("AP", "PR", "PRlow", "normal", "other") and lo <= r[3] < hi
                      and hc_lo <= (r[4] if np.isfinite(r[4]) else -99) < hc_hi])
        if len(v):
            print(f"  x {lo}-{hi} {nm:8s} n={len(v):4d} h177>0 {100 * (v > 0).mean():5.1f}% mean {v.mean():5.2f}")
