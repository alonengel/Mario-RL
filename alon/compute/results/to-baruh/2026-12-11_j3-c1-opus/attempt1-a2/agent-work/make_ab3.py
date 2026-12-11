import numpy as np, sys, json
# unit 59 (A): ReLU(c6 + kA5*c5 - tA)          adds dA to Q1-Q0  ("pit far edge > ~80 px ahead: wait")
# unit 76 (B): ReLU(c5 + c4 - kB*c6 - tB)      adds dB to Q1-Q0  ("far edge ~55-85 px ahead: jump / hold")
# cN = conv3 feature channel 40, row 6, column N
src, out = sys.argv[1], sys.argv[2]
p = json.loads(sys.argv[3])
w = dict(np.load(src))
f = lambda ch, r, c: ch * 49 + r * 7 + c
def setunit(U, feats, bias, d):
    w["7.weight"][U, :] = 0.0
    for (ch, r, c), v in feats.items(): w["7.weight"][U, f(ch, r, c)] = v
    w["7.bias"][U] = bias
    w["9.weight"][0, U] = -d / 2; w["9.weight"][1, U] = d / 2
setunit(59, {(40, 6, 6): 1.0, (40, 6, 5): p["kA5"]}, -p["tA"], p["dA"])
setunit(76, {(40, 6, 5): 1.0, (40, 6, 4): 1.0, (40, 6, 6): -p["kB"]}, -p["tB"], p["dB"])
for k in w: w[k] = w[k].astype(np.float32)
np.savez(out, **w); print("saved", out, p)
