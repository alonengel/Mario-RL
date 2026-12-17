"""Feasibility of a hand-built 'coming down next to a tall-pipe face' unit from existing input weights:
D = z349 - z463 (pre-activations of units 349 'tall-pipe lip at screen centre, Mario below it' and 463 'Mario stopped
in front of an obstacle'), computed from the cached conv features of calls 000 and 001. No weights are changed here.
Prints the distribution of D (and of z349) by situation, plus D along the 5 base deaths."""
import numpy as np

from p3c import HERE, ROOT, load_trace, weights

w = weights(1)
W7, b7 = w["7.weight"], w["7.bias"]
rec = {}
for call in (0, 1):
    t, _ = load_trace(call)
    z = np.load(ROOT / f"work/cache/feat_{call:03d}.npz")
    rows, f = z["rows"], z["feat"].astype(np.float32)
    z349 = f @ W7[349] + b7[349]
    z463 = f @ W7[463] + b7[463]
    P = np.load(HERE / f"lab_{call:03d}.npz")
    x = t["x_before"][rows]
    ph = P["phase"][rows]
    qm = t["q"][rows].max(1)
    ep = t["episode"][rows]
    pos = np.array([r - np.flatnonzero(t["episode"] == t["episode"][r])[0] for r in rows])
    rec[call] = dict(z349=z349, z463=z463, x=x, ph=ph, qm=qm, ep=ep, pos=pos)
Z349 = np.concatenate([rec[c]["z349"] for c in (0, 1)])
D = np.concatenate([rec[c]["z349"] - rec[c]["z463"] for c in (0, 1)])
X = np.concatenate([rec[c]["x"] for c in (0, 1)])
PH = np.concatenate([rec[c]["ph"] for c in (0, 1)])
QM = np.concatenate([rec[c]["qm"] for c in (0, 1)])
dist = np.min(np.abs(X[:, None] - np.array([594, 722, 898])[None]), 1)
cats = {
    "settled base (G, |d|<=3, Qmax<=10)": (PH == 0) & (dist <= 3) & (QM <= 10),
    "descending next to face (D, x within 20 before block)": (PH == 2) & (dist <= 20),
    "rising at base (U, |d|<=3)": (PH == 1) & (dist <= 3),
    "airborne zone running (U/D, Qmax>20, x 640-900)": ((PH == 1) | (PH == 2)) & (QM > 20) & (X >= 640) & (X <= 900),
    "airborne elsewhere (U/D, Qmax>20)": ((PH == 1) | (PH == 2)) & (QM > 20) & ((X < 560) | (X > 920)),
    "ground running elsewhere (G, Qmax>20)": (PH == 0) & (QM > 20),
}
for k, m in cats.items():
    print(f"{k:55s} n {m.sum():5d}  D p5/p50/p95 {np.percentile(D[m], [5, 50, 95]).round(1)}  z349 p50 {np.median(Z349[m]):.1f}  "
          f"frac(D>5 & z349>0) {((D[m] > 5) & (Z349[m] > 0)).mean():.2f}  frac(D>5) {(D[m] > 5).mean():.2f}")
print("\nalong the base deaths (call 001): pos: phase f-row z349 z463 D")
for e, p0, p1 in ((0, 62, 70), (1, 63, 70), (13, 60, 67), (19, 63, 70), (23, 72, 77)):
    d = rec[1]
    s = np.flatnonzero(d["ep"] == e)
    out = []
    for p in range(p0, p1 + 1):
        j = s[d["pos"][s] == p][0]
        out.append(f"{p}:{'GUDA?'[d['ph'][j]]}:{d['z349'][j]:.0f}/{d['z463'][j]:.0f}/D{d['z349'][j] - d['z463'][j]:.0f}")
    print(f"  ep {e:2d}: " + " ".join(out))
