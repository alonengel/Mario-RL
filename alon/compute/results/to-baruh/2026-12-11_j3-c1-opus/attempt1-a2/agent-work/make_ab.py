import numpy as np, sys, json
# Two hand-built units reading conv channel 40, bottom row (r6), columns c4..c6 (pit far-edge detector)
#  unit 59 (A): ReLU(c6 - kA*c5 - tA)              -> adds dA (negative) to Q1-Q0   "far edge > ~90 px ahead: wait"
#  unit 76 (B): ReLU(c5 + c4 - kB*c6 - tB)         -> adds dB (positive) to Q1-Q0   "far edge ~55-85 px ahead: jump / keep holding"
src, out = sys.argv[1], sys.argv[2]
p = json.loads(sys.argv[3])
w = dict(np.load(src))
f = lambda ch, r, c: ch * 49 + r * 7 + c
def setunit(U, feats, bias, d):
    w["7.weight"][U, :] = 0.0
    for (ch, r, c), v in feats.items(): w["7.weight"][U, f(ch, r, c)] = v
    w["7.bias"][U] = bias
    w["9.weight"][0, U] = -d / 2; w["9.weight"][1, U] = d / 2
if p.get("dA"):
    setunit(59, {(40, 6, 6): 1.0, (40, 6, 5): -p["kA"]}, -p["tA"], p["dA"])
if p.get("dB"):
    setunit(76, {(40, 6, 5): 1.0, (40, 6, 4): 1.0, (40, 6, 6): -p["kB"]}, -p["tB"], p["dB"])
for k in w: w[k] = w[k].astype(np.float32)
np.savez(out, **w); print("saved", out, p)
