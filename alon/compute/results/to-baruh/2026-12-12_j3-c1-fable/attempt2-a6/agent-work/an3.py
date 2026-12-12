import numpy as np, sys
np.set_printoptions(linewidth=400)
t = np.load("log/calls/000/trace.npz")
ep = t["episode"]; x = t["x_before"]
# ep 7 frame at x=1057 (mario mid-air) and x=1015 (on ground)
for e, xx in ((7,1057),(7,1015),(3,1057)):
    i = np.flatnonzero((ep==e)&(x==xx))[0]
    p = t["picture"][i]
    print("ep",e,"x",xx,"sky mode", np.bincount(p.ravel()).argmax())
    print(p[40:84, 20:60])
