import numpy as np
np.set_printoptions(linewidth=200, suppress=True, precision=3)
w = dict(np.load("base.npz"))
W9, b9, W7, b7 = w["9.weight"], w["9.bias"], w["7.weight"], w["7.bias"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
# correlation between action rows
C = np.corrcoef(W9)
print("corr of W9 rows:")
print("       " + " ".join(f"{n:>6s}" for n in names))
for i in range(12):
    print(f"{names[i]:>6s} " + " ".join(f"{C[i,j]:6.2f}" for j in range(12)))
# per hidden unit: the action it favors most relative to the mean
adv = W9 - W9.mean(0, keepdims=True)
best = adv.argmax(0)
print("hidden units whose most favored action is:", {names[a]: int((best==a).sum()) for a in range(12)})
# units with large W7 norms
n7 = np.linalg.norm(W7, axis=1)
idx = np.argsort(-n7)[:15]
print("largest W7 rows:", idx, np.round(n7[idx], 2))
print("their b7:", np.round(b7[idx], 3))
print("their W9 cols (R+A+B minus R+B, R+A+B minus R):", np.round(W9[4, idx] - W9[3, idx], 3), np.round(W9[4, idx]-W9[1, idx],3))
