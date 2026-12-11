import numpy as np, sys
sys.path.insert(0, "work")
from mario_y import mario_rows
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); q = t["q"]; dq = q[:, 1] - q[:, 0]
d = w["9.weight"][1] - w["9.weight"][0]
top, bot = mario_rows(t)
np.save("work/top_000.npy", top)
x = t["x_before"]; ep = t["episode"]; a = t["action"]
ground = top >= 64
sel = np.flatnonzero(ground & (x >= 990) & (x <= 1100))
print("on-ground decisions near pit1:", len(sel))
# bin by x
bins = np.arange(990, 1110, 7)
for b in bins:
    m = sel[(x[sel] >= b) & (x[sel] < b + 7)]
    if len(m):
        print(f"x {b}-{b+6}: n={len(m):2d} dq mean {dq[m].mean():+.2f} min {dq[m].min():+.2f} max {dq[m].max():+.2f}  act1 {a[m].mean():.2f}")
# contributions: compare x in [1022,1045] vs x in [995,1015] on ground
A = sel[(x[sel] >= 1022) & (x[sel] <= 1045)]
B = sel[(x[sel] >= 995) & (x[sel] <= 1015)]
cA = (H[A] * d).mean(0); cB = (H[B] * d).mean(0)
diff = cA - cB
o = np.argsort(diff)[::-1]
print(f"\nmean dq A(1022-1045)={dq[A].mean():+.2f} (n={len(A)})  B(995-1015)={dq[B].mean():+.2f} (n={len(B)})")
print("units raising dq most from B to A:")
for h in o[:15]:
    print(f"  {h:3d} d={d[h]:+.3f} actA {H[A,h].mean():.2f} actB {H[B,h].mean():.2f} contrib diff {diff[h]:+.3f}")
print("units lowering dq most from B to A:")
for h in o[::-1][:8]:
    print(f"  {h:3d} d={d[h]:+.3f} actA {H[A,h].mean():.2f} actB {H[B,h].mean():.2f} contrib diff {diff[h]:+.3f}")
