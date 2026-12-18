import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; st = t["step"]; pic = t["picture"]; x = t["x_before"]; a = t["action"]
np.set_printoptions(linewidth=250)
e = int(sys.argv[1])
for s in [int(v) for v in sys.argv[2].split(",")]:
    i = np.flatnonzero((ep == e) & (st == s))[0]
    r0, r1, c0, c1 = [int(v) for v in sys.argv[3].split(",")]
    print(f"ep {e} step {s} x {x[i]} a {a[i]} rows {r0}-{r1} cols {c0}-{c1}")
    print(pic[i, r0:r1, c0:c1])
