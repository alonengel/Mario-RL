"""Unit 298 (active only near the two pits and at the very start of the level): what do it and its
companions (20, 227, 421) look like before the pits, and at the start?  Pre-activations, statistics only."""
import numpy as np
from lib import load_call, load_w, stacks, feats, episodes, ACT

np.set_printoptions(precision=1, suppress=True, linewidth=250)
w = load_w()
W7, b7 = w["7.weight"].astype(np.float64), w["7.bias"].astype(np.float64)
U = [298, 20, 227, 421]
rows = []
for call in (0, 1, 2, 3):
    tr, res = load_call(call)
    idx, st = stacks(tr)
    x = tr["x_before"][idx].astype(int)
    sel = (x < 110) | ((x >= 1000) & (x < 1200)) | ((x >= 1300) & (x < 1460))
    f = feats(w, st[sel]).astype(np.float64)
    pre = f @ W7[U].T + b7[U]
    q = tr["q"][idx][sel].astype(np.float64)
    rows.append((call, x[sel], tr["episode"][idx][sel], tr["action"][idx][sel], pre, q, {r["episode"]: r["max_x"] for r in res["episodes"]}))
print("START (x < 110): pre-activation quantiles (5, 25, 50, 75, 95, max)")
P = np.concatenate([r[4][r[1] < 110] for r in rows]); X = np.concatenate([r[1][r[1] < 110] for r in rows])
for lo, hi in ((0, 30), (30, 50), (50, 70), (70, 110)):
    m = (X >= lo) & (X < hi)
    print(f"  x in [{lo},{hi}): n={m.sum()}", {u: np.round(np.quantile(P[m, i], [.05, .25, .5, .75, .95, 1.0]), 1).tolist() for i, u in enumerate(U)})
for name, lo, hi in (("PIT 1", 1040, 1150), ("PIT 2", 1330, 1450)):
    print(f"\n{name}: per episode  x:action:pre298/pre20/pre227  [Q(R+A)-Q(best other)]")
    for call, x, ep, a, pre, q, mx in rows:
        for e in sorted(set(ep.tolist())):
            k = (ep == e) & (x >= lo) & (x < hi)
            if k.sum() == 0:
                continue
            others = np.delete(q[k], 2, axis=1).max(1)
            print(f"  c{call} ep{e:2d} max_x {mx[e]:4d}: " + " ".join(f"{xx}:{ACT[aa]}:{p[0]:.0f}/{p[1]:.0f}/{p[2]:.0f}[{d:+.1f}]" for xx, aa, p, d in zip(x[k], a[k], pre[k], q[k][:, 2] - others)))
