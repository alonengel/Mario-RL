import numpy as np
np.set_printoptions(linewidth=220, suppress=True)
t = np.load("log/calls/000/trace.npz")
ep, st, xb, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
H = t["hidden"].astype(np.float32)
w = dict(np.load("base.npz")); W9, b9 = w["9.weight"], w["9.bias"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
maxq = q.max(1)
# sanity: recompute q from hidden
q2 = H @ W9.T + b9
print("max |q - recomputed| =", np.abs(q2 - q).max())
alive = (H > 0).mean(0)
print("units never active:", (alive == 0).sum(), " active <1%:", (alive < 0.01).sum(), " active >50%:", (alive > 0.5).sum())
low, high = maxq < 5, maxq > 50
ml, mh = H[low].mean(0), H[high].mean(0)
sel = (ml - mh) / (H.std(0) + 1e-6)
order = np.argsort(-sel)
print("units most selective for low-Q (stuck) states:")
for k in order[:15]:
    print(f"  unit {k:3d} mean_low {ml[k]:6.2f} mean_high {mh[k]:6.2f} act% low {np.mean(H[low,k]>0)*100:5.1f} high {np.mean(H[high,k]>0)*100:5.1f}"
          f"  W9 R+A+B {W9[4,k]:6.3f} R+B {W9[3,k]:6.3f} A {W9[5,k]:6.3f} L+A+B {W9[9,k]:6.3f}")
print("units most selective for high-Q states:")
for k in order[-8:]:
    print(f"  unit {k:3d} mean_low {ml[k]:6.2f} mean_high {mh[k]:6.2f}")
