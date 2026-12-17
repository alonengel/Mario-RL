"""Distributions of candidate release pre-activations built from existing unit pre-activations (current net), per
face group (unique states), plus their behaviour over all other states. Usage: combo.py 'u1:w1,u2:w2,...'"""
import hashlib
import sys

import numpy as np

from common import ME, load_call

spec = [(int(a), float(b)) for a, b in (t.split(":") for t in sys.argv[1].split(","))]
V, lab, info = [], [], []
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    fc = np.load(ME.parents[1] / "cache" / f"feat{c:03d}.npz")
    d["exact"], d["idx"] = fc["exact"], fc["idx"]
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    zc = T["zc"]
    v = sum(wt * zc[:, u] for u, wt in spec)
    L = np.full(len(h), "other", object)
    for p in (2, 3, 4):
        L[(face == p) & (k == 0)] = f"T0_{p}"
        L[(face == p) & (k == 1)] = f"T1_{p}"
        L[(face == p) & (k == 2)] = f"T2_{p}"
        L[(face == p) & (k >= 3) & (scr == 0) & (h < 6)] = f"S_{p}"
        L[(face == p) & (k >= 3) & (scr == 0) & (h >= 8)] = f"RF_{p}"
        L[(face == p) & (k >= 3) & (scr > 0)] = f"Fmove_{p}"
        L[(pr == p) & (h >= 25)] = f"PR_{p}"
        L[(pr == p) & (h < 25)] = f"PRlow_{p}"
        L[(pre == p) & (face == 0)] = f"AP_{p}"
    for i in np.flatnonzero(d["exact"]):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        V.append(v[i])
        lab.append(L[i])
        info.append((c, d["episode"][i], d["step"][i], d["x_before"][i], h[i], T["qc"][i].max()))
V = np.array(V)
lab = np.array(lab)
print("combo:", spec)
for p in (3, 4, 2):
    for n in ("AP", "T0", "T1", "T2", "S", "RF", "Fmove", "PR", "PRlow"):
        m = lab == f"{n}_{p}"
        if m.sum():
            q = np.percentile(V[m], [0, 10, 50, 90, 100])
            print(f"  pipe {p} {n:6s} n={m.sum():4d}  min {q[0]:6.1f} p10 {q[1]:6.1f} med {q[2]:6.1f} p90 {q[3]:6.1f} "
                  f"max {q[4]:6.1f}")
m = lab == "other"
q = np.percentile(V[m], [50, 90, 99, 99.9, 100])
print(f"  other n={m.sum()} med {q[0]:.1f} p90 {q[1]:.1f} p99 {q[2]:.1f} p99.9 {q[3]:.1f} max {q[4]:.1f}")
thr = float(sys.argv[2]) if len(sys.argv) > 2 else None
if thr is not None:
    print(f"other states above {thr}:")
    for i in np.flatnonzero(m & (V > thr))[:40]:
        c, e, s, x, h, mq = info[i]
        print(f"    c{c} e{e} step {s} x {x} h {h:.0f} maxQ {mq:.1f} value {V[i]:.1f}")
    print("  count:", int((m & (V > thr)).sum()))
