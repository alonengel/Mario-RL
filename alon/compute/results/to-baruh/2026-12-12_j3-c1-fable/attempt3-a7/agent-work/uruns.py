import sys, json
import numpy as np
spec = json.loads(sys.argv[1]); bias = float(sys.argv[2]); call = int(sys.argv[3]); ox = int(sys.argv[4])
def fi(ch, row, col): return ch * 49 + row * 7 + col
f = np.load(f"work/feats_{call:03d}.npz"); t = np.load(f"log/calls/{call:03d}/trace.npz")
X = f["feats"].astype(np.float32); xb = t["x_before"]; ep = t["episode"]; st = t["step"]; act = t["action"]; rnd = t["random"]; d = t["q"][:, 1] - t["q"][:, 0]; mrow = f["mrow"]
u = np.full(len(X), bias, np.float32)
for (c, r, k), wt in spec: u += wt * X[:, fi(c, r, k)]
u = np.maximum(u, 0)
for e in range(30):
    m = np.where((ep == e) & (np.abs(xb - ox) < 6))[0]
    if len(m) < 8: continue
    s = "".join(("U" if u[i] > 0 else ".") for i in m)
    a = "".join(str(act[i]) for i in m)
    r = "".join(("^" if mrow[i] >= 0 else "_") for i in m)
    print(f"ep {e:2d} n {len(m):3d}\n   U   {s}\n   act {a}\n   air {r}")
