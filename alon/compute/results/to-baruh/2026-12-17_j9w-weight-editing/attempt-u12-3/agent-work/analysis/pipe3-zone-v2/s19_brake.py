"""Leftward actions in the air right after clearing pipe 2 (x 596-640, airborne, Qmax > 20), calls 000 + 001:
how often, which units push L+A / L+B over R+A+B there, and where else those units fire (x histogram)."""
import numpy as np

from p3c import HAS_L, HERE, SHORT, load_trace, exact_hidden, weights

w = weights(1)
W9 = w["9.weight"].astype(np.float64)
recs = []
allh, allx, allq = [], [], []
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    P = np.load(HERE / f"lab_{call:03d}.npz")
    x, ph, act = t["x_before"][rows], P["phase"][rows], t["action"][rows]
    allh.append(h)
    allx.append(x)
    allq.append(q)
    sel = (x >= 596) & (x <= 640) & ((ph == 1) | (ph == 2) | (ph == 3)) & (q.max(1) > 20)
    for j in np.flatnonzero(sel):
        recs.append((call, int(t["episode"][rows[j]]), int(x[j]), int(q[j].argmax()), h[j].astype(np.float64), q[j]))
H = np.concatenate(allh)
X = np.concatenate(allx)
QM = np.concatenate(allq).max(1)
left = [r for r in recs if HAS_L[r[3]]]
print(f"airborne rows x 596-640 (Qmax>20): {len(recs)}; argmax leftward: {len(left)} "
      f"({', '.join(sorted(set(SHORT[r[3]] for r in left)))}); games: {sorted(set((r[0], r[1]) for r in left))}")
C = np.array([r[4] * (W9[r[3]] - W9[4]) for r in left])
m = C.mean(0)
top = np.argsort(-m)[:8]
print("mean contribution to Q[chosen L-action] - Q[RAB] over those rows: " + " ".join(f"u{u}:{m[u]:+.2f}" for u in top))
for u in top[:5]:
    act = H[:, u] > 1
    hist = np.histogram(X[act], bins=[0, 200, 400, 560, 596, 640, 700, 760, 900, 1200, 3200])[0]
    print(f"  u{u}: W9 L+A {W9[7, u]:+.3f} L+B {W9[8, u]:+.3f} RAB {W9[4, u]:+.3f} RA {W9[2, u]:+.3f} | active rows {act.sum()} "
          f"(Qmax>20: {(act & (QM > 20)).sum()}); x bins [0,200,400,560,596,640,700,760,900,1200,3200]: {hist.tolist()}")
