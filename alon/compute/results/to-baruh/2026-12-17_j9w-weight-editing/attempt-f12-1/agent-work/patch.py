import numpy as np, sys
np.set_printoptions(linewidth=400)
t = np.load("log/calls/000/trace.npz")
E, s = int(sys.argv[1]), int(sys.argv[2])
r0,r1,c0,c1 = [int(v) for v in sys.argv[3:7]]
i = np.flatnonzero((t["episode"]==E)&(t["step"]==s))[0]
print("x", t["x_before"][i], "a", t["action"][i])
p = t["picture"][i]
for r in range(r0,r1):
    print("%2d "%r + " ".join("%3d"%v for v in p[r,c0:c1]))
