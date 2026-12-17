"""Q margins under the current network (log/steps/02) per motion class in the pipe-3 gap (x 641..722),
unique recorded states of calls 000-002 (rows whose action prefix repeats in a later call are dropped).
dA = Q(best A action) - Q(best non-A action);  dRab = Q[R+A+B] - max(Q[noop], Q[R+B], Q[R], Q[L], Q[up], Q[down])."""
import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, pre, qfrom

w2 = load_net(NETS[2])
rows = []
for c in (0, 1, 2):
    d = load_call(c)
    cl = np.load(ME / f"classes{c:03d}.npz")
    tr = np.load(ME / f"track{c:03d}.npz")
    q = qfrom(w2, pre(w2, d["feat"]))
    x = d["x_before"]
    sel = (x >= 641) & (x <= 722) & ~cl["dup"] & d["exact"]
    for i in np.flatnonzero(sel):
        rows.append((c, int(d["episode"][i]), int(d["step"][i]), int(x[i]), float(tr["height"][i]), cl["cls"][i],
                     bool(cl["prevA"][i]), q[i], int(d["action"][i]), bool(d["random"][i])))
cls = np.array([r[5] for r in rows])
Q = np.array([r[7] for r in rows])
dA = Q[:, HAS_A].max(1) - Q[:, ~HAS_A].max(1)
nonA = [0, 1, 3, 6, 8, 10, 11]
dR = Q[:, 4] - Q[:, nonA].max(1)
pA = np.array([r[6] for r in rows])
for k in ["FALL", "APEX", "LANDF", "LANDH", "GNDF", "GNDH", "RISE1", "RISE2", "RISE3", "RISE4"]:
    for prev in (False, True):
        m = (cls == k) & (pA == prev)
        if m.sum() == 0:
            continue
        g = np.argmax(Q[m], 1)
        hist = np.bincount(g, minlength=12)
        top = ", ".join(f"{SHORT[j]}:{hist[j]}" for j in np.argsort(hist)[::-1][:4] if hist[j])
        print(f"{k:6s} prevA={'A' if prev else '-'} n={m.sum():4d}  A-greedy {100 * (dA[m] > 0).mean():5.1f}%  "
              f"dA p10/50/90 {np.percentile(dA[m], 10):+6.2f} {np.median(dA[m]):+6.2f} {np.percentile(dA[m], 90):+6.2f}"
              f"  | {top}")
np.save(ME / "gaprows.npy", np.array(rows, dtype=object), allow_pickle=True)
