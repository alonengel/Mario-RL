import numpy as np
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; P = t["picture"]; q = t["q"]; a = t["action"]; r = t["random"]; st = t["step"]
# locate HUD coin icon: find pixels in rows 0..16 whose value varies a lot within a stall
m = np.flatnonzero((ep == 1) & (x >= 714) & (x <= 725))
S = P[m].astype(float)
v = S.std(0)
ys, xs = np.nonzero(v > 8)
print("varying pixels during stall (row,col,std,min,max):")
for yy, xx in list(zip(ys, xs))[:40]:
    print(f"  ({yy},{xx}) std {v[yy,xx]:.1f} min {S[:,yy,xx].min():.0f} max {S[:,yy,xx].max():.0f}")
print("n varying", len(ys), "rows", sorted(set(ys.tolist())), "cols", sorted(set(xs.tolist())))
