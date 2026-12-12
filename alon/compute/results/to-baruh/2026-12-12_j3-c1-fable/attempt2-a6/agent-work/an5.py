import numpy as np, sys
np.set_printoptions(linewidth=400)
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; x = t["x_before"]
for e, xx in ((7,1057),(7,1015),(0,1040),(3,1183)):
    i = np.flatnonzero((ep==e)&(x==xx))[0]
    p = t["picture"][i].astype(int)
    print("ep",e,"x",xx)
    for r in range(40,84):
        print(f"{r:2d} " + " ".join(f"{v:3d}" for v in p[r, 30:56]))
