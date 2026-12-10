"""The hidden units that never fire in the baseline games: how far below zero are they? (statistics)"""
import numpy as np

w = dict(np.load("base.npz"))
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
z = np.load("work/feat_000.npz")
F, valid = z["feat"].astype(np.float32)[z["valid"]], z["valid"]
pre = F @ W7.T + b7
mx, mean = pre.max(0), pre.mean(0)
dead = np.flatnonzero(mx <= 0)
print("units whose pre-activation is never > 0 in the baseline games:", len(dead))
n7 = np.linalg.norm(W7, axis=1)
order = dead[np.argsort(n7[dead])]
print("unit  |W7 row|   b7    max pre   mean pre   W9[0]   W9[1]")
for h in order[:25]:
    print(f"{h:4d}  {n7[h]:7.3f} {b7[h]:6.3f} {mx[h]:8.3f} {mean[h]:9.3f} {W9[0, h]:7.3f} {W9[1, h]:7.3f}")
print("...")
for h in order[-5:]:
    print(f"{h:4d}  {n7[h]:7.3f} {b7[h]:6.3f} {mx[h]:8.3f} {mean[h]:9.3f} {W9[0, h]:7.3f} {W9[1, h]:7.3f}")
