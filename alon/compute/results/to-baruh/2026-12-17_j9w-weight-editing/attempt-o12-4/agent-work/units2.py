import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load("base.npz")); W9, b9 = w["9.weight"], w["9.bias"]
names = ["NOOP","R","R+A","R+B","RAB","A","L","L+A","L+B","LAB","D","U"]
maxq = q.max(1)
live = np.flatnonzero((H > 0).any(0))
np.save("work/live_units.npy", live)
print("live units:", len(live))
low, high = maxq < 5, maxq > 50
contrib = H * 1.0  # activation
print(" unit act%  mean  meanLow meanHigh corrQ | W9 col minus its mean (x100):  " + " ".join(f"{n:>5s}" for n in names) + " | colmean")
rows = []
for k in live:
    a = H[:, k]
    c = np.corrcoef(a, maxq)[0, 1]
    col = W9[:, k]; adv = col - col.mean()
    rows.append((k, (a > 0).mean(), a.mean(), a[low].mean(), a[high].mean(), c, adv, col.mean()))
rows.sort(key=lambda r: r[5])
for k, f, m, ml, mh, c, adv, cm in rows:
    print(f" {k:4d} {f*100:4.0f} {m:6.2f} {ml:6.2f} {mh:6.2f} {c:6.2f} | " + " ".join(f"{v*100:5.0f}" for v in adv) + f" | {cm:6.3f}")
