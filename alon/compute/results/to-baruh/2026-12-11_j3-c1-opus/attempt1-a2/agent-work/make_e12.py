import numpy as np, sys
# E2: unit 59 repurposed as "pit edge still far ahead": ReLU(F40(r6,c6) - theta), adds dA to Q1-Q0
# E1: unit 489's preference (W9[1]-W9[0]) set to 0 (both rows set to their mean)
src, out = sys.argv[1], sys.argv[2]
theta, dA = float(sys.argv[3]), float(sys.argv[4])
w = dict(np.load(src))
U = 59; f = lambda ch, r, c: ch * 49 + r * 7 + c
w["7.weight"][U, :] = 0.0
w["7.weight"][U, f(40, 6, 6)] = 1.0
w["7.bias"][U] = -theta
w["9.weight"][0, U] = -dA / 2
w["9.weight"][1, U] = dA / 2
m = (w["9.weight"][0, 489] + w["9.weight"][1, 489]) / 2
w["9.weight"][0, 489] = m; w["9.weight"][1, 489] = m
for k in w: w[k] = w[k].astype(np.float32)
np.savez(out, **w); print("saved", out)
