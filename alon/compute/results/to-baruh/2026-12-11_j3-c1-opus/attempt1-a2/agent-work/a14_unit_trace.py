# For one unit: where is it active? list (x, y, action, activation, contribution) grouped by episode segments
import numpy as np, sys
w = dict(np.load("base.npz")); t = dict(np.load("log/calls/000/trace.npz"))
H = t["hidden"].astype(np.float32); d = w["9.weight"][1] - w["9.weight"][0]
top = np.load("work/top_000.npy")
u = int(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
x = t["x_before"]; ep = t["episode"]
act = H[:, u]
on = act > thr
print(f"unit {u}: d={d[u]:+.3f}, active>{thr} in {on.sum()} decisions")
hist, edges = np.histogram(x[on], bins=np.arange(0, 3200, 50))
for c, e in zip(hist, edges):
    if c: print(f"  x {e:4d}-{e+49}: {c:3d}  mean act {act[on & (x>=e) & (x<e+50)].mean():.2f}  frac in-air(y<62) {np.mean(top[on & (x>=e) & (x<e+50)] < 62):.2f}")
