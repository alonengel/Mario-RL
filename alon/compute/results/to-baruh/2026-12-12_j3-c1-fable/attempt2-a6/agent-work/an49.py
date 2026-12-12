import numpy as np
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]
px, lo = 448, 330; sx = px - 14
rows = []
for e in range(30):
    m = np.flatnonzero((ep == e) & (x >= lo) & (x <= sx + 1))
    if m.size == 0: continue
    nst = int(((x[m] >= sx - 2) & (x[m] <= sx + 1)).sum())
    app = m[x[m] < sx - 2]
    z = app[(px - x[app] >= 18) & (px - x[app] <= 100)]
    s = "".join((("J" if a[i] else "o") if r[i] else str(a[i])) for i in z)
    d = " ".join(f"{dq[i]:+.1f}" for i in z)
    rows.append((nst, e, s, d))
for nst, e, s, d in sorted(rows):
    print(f"   ep{e:2d} stall {nst:3d} | D 100..18: {s:14s} | {d}")
