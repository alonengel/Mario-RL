import numpy as np
from lib import load_w, ACT
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w = load_w()
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
n7 = np.linalg.norm(W7, axis=1)
order = np.argsort(-n7)
print("largest W7 row norms:", [(int(i), round(float(n7[i]), 2)) for i in order[:15]])
print("smallest W7 row norms:", [(int(i), round(float(n7[i]), 2)) for i in order[-10:]])
# W9 columns: spread across actions
W9c = W9 - W9.mean(0, keepdims=True)
spread = np.linalg.norm(W9c, axis=0)
o2 = np.argsort(-spread)
print("\nunits with largest action-spread in W9 (unit, spread, centered column):")
for i in o2[:25]:
    print(int(i), round(float(spread[i]), 3), "b7=%.3f" % b7[i], "n7=%.2f" % n7[i], W9c[:, i])
# spatial energy of W7 per location
E = (W7.reshape(512, 64, 7, 7) ** 2).sum(axis=(0, 1))
print("\nW7 energy per (row, col) of the 7x7 map:\n", E)
