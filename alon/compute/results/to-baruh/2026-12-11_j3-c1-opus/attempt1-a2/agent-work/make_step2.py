import numpy as np, sys, json
# start from step 1's network, refine the two pit units, add a 'wait' unit for the brick+Goomba stretch at x~1430-1470
src, out = sys.argv[1], sys.argv[2]
p = json.loads(sys.argv[3])
w = dict(np.load(src))
f = lambda ch, r, c: ch * 49 + r * 7 + c
def setunit(U, feats, bias, d):
    w["7.weight"][U, :] = 0.0
    for (ch, r, c), v in feats.items(): w["7.weight"][U, f(ch, r, c)] = v
    w["7.bias"][U] = bias
    w["9.weight"][0, U] = -d / 2; w["9.weight"][1, U] = d / 2
setunit(59, {(40, 6, 6): 1.0, (40, 6, 5): p["kA5"]}, -0.3, -8.0)
setunit(76, {(40, 6, 5): 1.0, (40, 6, 4): 1.0, (40, 6, 6): -p["kB"]}, -0.3, 4.0)
if p.get("dW"):
    setunit(p.get("UW", 285), {(25, 3, 2): 1.0, (25, 3, 1): 1.0, (25, 3, 0): -1.0}, -p["tW"], p["dW"])
for k in w: w[k] = w[k].astype(np.float32)
np.savez(out, **w); print("saved", out, p)
