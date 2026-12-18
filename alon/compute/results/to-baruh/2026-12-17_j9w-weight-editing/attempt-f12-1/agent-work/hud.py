import numpy as np
np.set_printoptions(linewidth=250)
t = np.load("log/calls/000/trace.npz")
ep, st, x, a = t["episode"], t["step"], t["x_before"], t["action"]
p = t["picture"]
m = np.flatnonzero(ep==3)
# variance over time of each pixel in the top 14 rows during the static part (s 300..400)
seg = m[300:400]
v = p[seg, :14, :].astype(np.float32).std(0)
print("std of top rows during static segment (rows 0-13), x10:")
for r in range(14):
    print("%2d "%r + "".join("%3d"%min(99,int(v[r,c]*1)) for c in range(84)))
