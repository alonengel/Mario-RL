import numpy as np, sys
# unit A: "pit edge still far ahead" = ReLU(1.0*F40(r6,c6) - 0.5*F40(r6,c5) - 0.1), contributes dA to Q1-Q0
src = sys.argv[1]; out = sys.argv[2]; dA = float(sys.argv[3]); zero489 = sys.argv[4] == "1"
w = dict(np.load(src))
U = 59
f = lambda ch, r, c: ch * 49 + r * 7 + c
w["7.weight"][U, :] = 0.0
w["7.weight"][U, f(40, 6, 6)] = 1.0
w["7.weight"][U, f(40, 6, 5)] = -0.5
w["7.bias"][U] = -0.1
w["9.weight"][0, U] = -dA / 2
w["9.weight"][1, U] = dA / 2
if zero489:
    d = w["9.weight"][1, 489] - w["9.weight"][0, 489]
    w["9.weight"][1, 489] -= d / 2; w["9.weight"][0, 489] += d / 2
for k in w: w[k] = w[k].astype(np.float32)
np.savez(out, **w)
print("saved", out)
