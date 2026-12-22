"""Which conv3 channels are 'Mario-specific' (silent when no Mario is in the receptive field)?
And among them, how do they respond to falling / rising / still Mario?"""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
z = np.load("work/c3_base.npz")
c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
t, r = load_trace(0)
s, valid = stacks(t)
sk = s[keepidx]
N = len(c3)
# near[i, R, C] = any Mario cell (any frame) inside the 5x5 receptive field of conv3 cell (R, C)
near = np.zeros((N, 7, 8), bool)
for i in range(N):
    ms = np.argwhere(sk[i] == 3)
    for _, y, x in ms:
        for R in range(7):
            if abs(2 * R - y) <= 2:
                for C in range(8):
                    if abs(2 * C - x) <= 2:
                        near[i, R, C] = True
ok = (rows >= 0).all(1)
d32 = rows[:, 3] - rows[:, 2]; d31 = rows[:, 3] - rows[:, 1]
fall = ok & ((d32 > 0) | (d31 > 0))
rise = ok & ((d32 < 0) | (d31 < 0)) & ~fall
still = ok & (d32 == 0) & (d31 == 0)
far = ~near
print("ch | far: mean, p99, max, frac>0.3 || near-sum (sum over near cells): mean fall / rise / still | frac(near-sum>0.5) fall/rise/still")
out = []
for k in range(64):
    a = c3[:, k]
    af = a[far]
    ns = (a * near).sum(axis=(1, 2))
    out.append((k, af.mean(), np.percentile(af, 99), af.max(), (af > 0.3).mean(), ns[fall].mean(), ns[rise].mean(), ns[still].mean(),
                (ns[fall] > 0.5).mean(), (ns[rise] > 0.5).mean(), (ns[still] > 0.5).mean()))
for o in sorted(out, key=lambda x: x[2]):
    print("ch %2d | far mean %.3f p99 %.2f max %.2f frac>0.3 %.3f || near-sum fall %.2f rise %.2f still %.2f | frac>0.5: %.2f %.2f %.2f" % o)
