import numpy as np
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; P = t["picture"].astype(int)
for e, xx in ((1, 537), (1, 565), (2, 664)):
    i = np.flatnonzero((ep == e) & (x == xx))[0]
    print("ep", e, "x", xx)
    for r in (50, 54, 57, 60, 64, 68, 70):
        print(f"  row {r}: " + " ".join(f"{v:3d}" for v in P[i][r, 36:84]))
