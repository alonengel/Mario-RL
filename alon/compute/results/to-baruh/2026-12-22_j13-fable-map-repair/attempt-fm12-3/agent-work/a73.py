"""Which recorded decisions (call 7) would change with +k on R+A / R+A+B for units 462 and 263?  Show them grouped."""
import sys
import numpy as np
from common import *
from desc import describe_all
k = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
t, r = load_trace(7); d = describe_all(t)
H = t["hidden"]; Q = t["q"]; x = t["x_before"]
keep = (t["step"] < 450) & (d["mr"] >= 0)
act = H[:, 462] + H[:, 263]
q = Q.copy(); q[:, [2, 4]] += (k * act)[:, None]
g0 = Q.argmax(1); g = q.argmax(1)
ch = np.flatnonzero(keep & (g != g0))
J = [2, 4, 5, 7, 9]
newA = np.isin(g[ch], J) & ~np.isin(g0[ch], J)
print(f"k={k}: changed {len(ch)}; of them: a non-A action becomes R+A/R+A+B in {int(newA.sum())}, an A action only changes direction in {int((~newA).sum())}")
import collections
c = collections.Counter()
for i in ch[newA]:
    zone = "pit edge (dx<=2, ground)" if (d["ground"][i] and d["mr"][i] == 10 and d["pit_dx"][i] <= 2) else ("ground row 10" if d["ground"][i] and d["mr"][i] == 10 else ("ground elevated" if d["ground"][i] else "air"))
    c[(zone, int(x[i] // 300 * 300))] += 1
for (zone, xz), n in sorted(c.items()):
    print(f"   {zone:26s} x {xz:4d}-{xz + 299:4d}: {n}")
shown = 0
for i in ch[newA]:
    if d["ground"][i] and d["mr"][i] == 10 and d["pit_dx"][i] > 2 and shown < 4:
        shown += 1
        print(f"\nep {t['episode'][i]} step {t['step'][i]} x {x[i]} {ACT[g0[i]]} -> {ACT[g[i]]}  (u462 {H[i, 462]:.1f}, u263 {H[i, 263]:.1f})")
        print(show(t["picture"][i]))
