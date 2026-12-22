"""Where do the 'Mario moves down' channels (8, 26, 61) and 'moves up' channels (38, 7) fire when Mario is NOT in the receptive field?"""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz")
c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
t, r = load_trace(0)
s, valid = stacks(t)
sk = s[keepidx]
N = len(c3)
near = np.zeros((N, 7, 8), bool)
for i in range(N):
    ms = np.argwhere(sk[i] == 3)
    for _, y, x in ms:
        R0, R1 = max(0, (y - 2 + 1) // 2), min(6, (y + 2) // 2)
        C0, C1 = max(0, (x - 2 + 1) // 2), min(7, (x + 2) // 2)
        near[i, R0:R1 + 1, C0:C1 + 1] = True
far = ~near
np.save("work/near_base.npy", near)
for k in (8, 26, 61, 63, 46, 55, 35, 38, 7, 0, 27):
    a = c3[:, k]
    m = (a * far).sum(0) / np.maximum(far.sum(0), 1)
    f = ((a > 0.5) & far).sum(0) / np.maximum(far.sum(0), 1)
    print(f"\nch {k}: mean activation when Mario is far, per cell (rows R=0..6, cols C=0..7); then frac > 0.5")
    print(m)
    print(f)
