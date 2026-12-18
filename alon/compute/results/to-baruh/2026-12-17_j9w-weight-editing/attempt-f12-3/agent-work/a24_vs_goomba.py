"""Linear value read-out V_S (21 always-on units) along the approach to the first goomba, per episode.
Statistics only.  a24 CALL"""
import sys
import numpy as np
from lib import load_call, load_w, stacks, feats, episodes, ACT

np.set_printoptions(precision=1, suppress=True, linewidth=250)
call = int(sys.argv[1])
tr, res = load_call(call)
w = load_w()
W7, b7, W9, b9 = (w[k].astype(np.float64) for k in ("7.weight", "7.bias", "9.weight", "9.bias"))
S = [79, 92, 102, 132, 148, 162, 166, 170, 179, 234, 248, 267, 280, 310, 313, 389, 427, 446, 447, 471, 480]
m = W9.mean(0)
idx, st = stacks(tr)
x_all, ep_all = tr["x_before"][idx].astype(int), tr["episode"][idx]
sel = (x_all >= 200) & (x_all <= 330)
f = feats(w, st[sel]).astype(np.float64)
pre = f @ W7.T + b7
h = np.maximum(pre, 0)
qbar = h @ m + b9.mean()
VS = pre[:, S] @ m[S] + b9.mean()
q = tr["q"][idx][sel].astype(np.float64)
a = tr["action"][idx][sel]
x, ep = x_all[sel], ep_all[sel]
dead = {r["episode"] for r in res["episodes"] if r["max_x"] < 330}
print("inactive among the 21 units in this region (fraction of states):", {u: round(float((pre[:, u] <= 0).mean()), 3) for u in S if (pre[:, u] <= 0).any()})
for e in sorted(set(ep.tolist())):
    k = ep == e
    tag = "DIES" if e in dead else "ok  "
    print(f"ep {e:2d} {tag} " + " ".join(f"{xx}:{ACT[aa]}:{qm:.0f}/{vs:.0f}" for xx, aa, qm, vs in zip(x[k], a[k], q[k].max(1), VS[k])))
err = VS - qbar
print("\nerror V_S - mean Q in this region: quantiles", np.quantile(err, [0.05, 0.25, 0.5, 0.75, 0.95]))
