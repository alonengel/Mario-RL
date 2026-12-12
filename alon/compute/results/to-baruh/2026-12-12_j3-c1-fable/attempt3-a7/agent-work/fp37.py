import sys
import numpy as np
calls = [0, 1, 2]
def fi(ch, row, col): return ch * 49 + row * 7 + col
for name, feat in (("ch37[6,1]", (37,6,1)), ("ch19[5,2]", (19,5,2)), ("ch40[6,0]", (40,6,0))):
    tot = 0; rows = []
    for call in calls:
        f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz"); p = np.load(f"work/pit_{call:03d}.npz")
        a = f["feats"][:, fi(*feat)].astype(np.float32); xb = t["x_before"]; ep = t["episode"]; d = t["q"][:, 1] - t["q"][:, 0]; pl = p["pl"]
        N = len(xb); static = np.zeros(N, bool)
        for i in range(2, N):
            if ep[i-2] == ep[i] and xb[i] == xb[i-1] == xb[i-2]: static[i] = True
        m = (a > 0.05) & (pl < 0) & f["valid"]
        for i in np.where(m)[0]:
            rows.append((call, int(ep[i]), int(xb[i]), float(a[i]), float(d[i]), bool(static[i])))
    rows = np.array(rows)
    print(f"== {name}: no-pit activations {len(rows)}; static {int(rows[:,5].sum())}")
    for b in np.unique((rows[:, 2] // 40) * 40):
        mm = (rows[:, 2] // 40) * 40 == b
        print(f"   x~{int(b)}: n {mm.sum()} (static {int(rows[mm, 5].sum())}) feature mean {rows[mm, 3].mean():.2f} max {rows[mm, 3].max():.2f} | native d mean {rows[mm, 4].mean():+.2f} min {rows[mm, 4].min():+.2f} max {rows[mm, 4].max():+.2f}")
