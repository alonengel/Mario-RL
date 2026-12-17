"""Compare hidden units between descending and ascending (in-air) decisions, using the template labels."""
import numpy as np

names = ["NOOP", "R", "R+A", "R+B", "RAB", "A", "L", "L+A", "L+B", "LAB", "D", "U"]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
w = dict(np.load("base.npz"))
W9 = w["9.weight"]
D = {k: [] for k in ["H", "q", "ep", "st", "x", "act", "row", "sad", "dy", "sadp", "call"]}
for c in ["000", "001"]:
    t = np.load("log/calls/" + c + "/trace.npz")
    a = np.load("work/air_" + c + ".npz")
    D["H"].append(t["hidden"].astype(np.float32)); D["q"].append(t["q"]); D["ep"].append(t["episode"])
    D["st"].append(t["step"]); D["x"].append(t["x_before"]); D["act"].append(t["action"])
    D["row"].append(a["row"]); D["sad"].append(a["sad"]); D["dy"].append(a["dy"])
    sp = np.r_[99.0, a["sad"][:-1]]
    sp[np.r_[True, t["episode"][1:] != t["episode"][:-1]]] = 99.0
    D["sadp"].append(sp); D["call"].append(np.full(len(t["step"]), int(c)))
D = {k: np.concatenate(v) for k, v in D.items()}
H, q = D["H"], D["q"]
maxq = q.max(1)
air = (D["sad"] < 8) & (D["sadp"] < 8)
desc = air & (D["dy"] >= 2) & (maxq > 20)
asc = air & (D["dy"] <= -2) & (maxq > 20)
print("descending decisions:", desc.sum(), " ascending:", asc.sum())
prefA = q[:, A].max(1) - q[:, N].max(1)
print("prefA descending pct 25/50/75:", np.round(np.percentile(prefA[desc], [25, 50, 75]), 2),
      " ascending:", np.round(np.percentile(prefA[asc], [25, 50, 75]), 2))
print("greedy A-actions while descending: %.0f%%, ascending: %.0f%%" % (
    np.isin(D["act"][desc], A).mean() * 100, np.isin(D["act"][asc], A).mean() * 100))
live = np.load("work/live_units.npy")
res = []
for k in live:
    a, b = H[desc, k], H[asc, k]
    s = (a.mean() - b.mean()) / (np.sqrt(0.5 * (a.var() + b.var())) + 1e-6)
    res.append((s, k, a.mean(), b.mean(), np.mean(a > 0), np.mean(b > 0)))
res.sort()
print("units more active when ASCENDING:")
for s, k, a, b, fa, fb in res[:8]:
    print("  unit %3d d'=%6.2f desc mean %6.2f (on %3.0f%%)  asc mean %6.2f (on %3.0f%%)  W9 RAB-RB %+.2f" % (k, s, a, fa * 100, b, fb * 100, W9[4, k] - W9[3, k]))
print("units more active when DESCENDING:")
for s, k, a, b, fa, fb in res[::-1][:8]:
    print("  unit %3d d'=%6.2f desc mean %6.2f (on %3.0f%%)  asc mean %6.2f (on %3.0f%%)  W9 RAB-RB %+.2f" % (k, s, a, fa * 100, b, fb * 100, W9[4, k] - W9[3, k]))
np.savez("work/labels_all.npz", desc=desc, asc=asc, air=air)
