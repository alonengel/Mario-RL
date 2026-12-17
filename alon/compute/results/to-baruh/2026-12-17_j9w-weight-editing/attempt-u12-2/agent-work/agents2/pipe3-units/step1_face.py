"""What the step-1 unit 177 does near pipe 3: for unique gap/face states (x 680..722) compare the greedy action of the
current network (log/steps/02) with the same network without unit 177's output (9.weight[:,177] = 0), by class.
Also lists the in-air decisions near the face where 177 turns a release into an A press."""
import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, pre, qfrom

w2 = load_net(NETS[2])
w2n = {k: v.copy() for k, v in w2.items()}
w2n["9.weight"][:, 177] = 0.0
rows = []
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    tr = np.load(ME / f"track{c:03d}.npz")
    x = d["x_before"]
    sel = np.flatnonzero((x >= 680) & (x <= 722) & ~cl["dup"] & d["exact"])
    z = pre(w2, d["feat"][sel])
    q1 = qfrom(w2, z)
    q0 = qfrom(w2n, z)
    for k, i in enumerate(sel):
        rows.append((c, int(d["episode"][i]), int(d["step"][i]), int(x[i]), float(tr["height"][i]), str(cl["cls"][i]),
                     bool(cl["prevA"][i]), int(np.argmax(q1[k])), int(np.argmax(q0[k])), float(np.maximum(z[k, 177], 0)),
                     int(d["action"][i]), bool(d["random"][i])))
cls = np.array([r[5] for r in rows])
a1 = np.array([r[7] for r in rows]); a0 = np.array([r[8] for r in rows])
u177 = np.array([r[9] for r in rows])
for k in ["FALL", "APEX", "RISE1", "RISE2", "RISE3", "RISE4", "LANDF", "LANDH", "GNDF", "GNDH"]:
    m = cls == k
    if m.sum() == 0:
        continue
    print(f"{k:6s} n={m.sum():4d}  177 active {100 * (u177[m] > 0).mean():5.1f}%  A-greedy with 177 "
          f"{100 * HAS_A[a1[m]].mean():5.1f}%  without {100 * HAS_A[a0[m]].mean():5.1f}%")
print("\nair decisions (FALL/APEX) where 177 changes no-A -> A:")
for r in rows:
    if r[5] in ("FALL", "APEX") and HAS_A[r[7]] and not HAS_A[r[8]]:
        print(f"  c{r[0]} ep{r[1]:2d} s{r[2]:3d} x{r[3]} h{r[4]:5.1f} {r[5]} prevA={'A' if r[6] else '-'} "
              f"u177={r[9]:5.1f}  with177 {SHORT[r[7]]}  without {SHORT[r[8]]}  recorded {SHORT[r[10]]}{'*' if r[11] else ''}")
