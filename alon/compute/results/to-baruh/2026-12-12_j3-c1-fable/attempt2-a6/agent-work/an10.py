import numpy as np
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; x = t["x_before"]
for e, xx, c0, c1 in ((21,1483,50,76),(21,1469,56,84),(26,270,38,70)):
    i = np.flatnonzero((ep==e)&(x==xx))[0]
    p = t["picture"][i].astype(int)
    print("ep",e,"x",xx, "cols", c0, c1)
    for r in range(62,74):
        print(f"{r:2d} " + " ".join(f"{v:3d}" for v in p[r, c0:c1]))
