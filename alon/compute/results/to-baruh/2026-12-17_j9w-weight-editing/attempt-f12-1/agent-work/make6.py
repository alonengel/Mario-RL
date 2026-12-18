import numpy as np, sys
base = dict(np.load("base.npz"))
w = dict(np.load("work/try5.npz"))
nu = float(sys.argv[1]); dst = sys.argv[2]
r122, c122 = base["7.weight"][122].astype(np.float64), float(base["7.bias"][122])
r89,  c89  = base["7.weight"][89].astype(np.float64),  float(base["7.bias"][89])
# "danger present" units 0 and 1:  3*(p122 - 10) - nu*p89   (unit 89 > 0 = goomba PAIR ahead: no release there;
#                                                            unit 89 << 0 at the single first goomba: release as before, a little earlier)
for u, off in ((0, 30.0), (1, 42.0)):
    w["7.weight"][u] = (3*r122 - nu*r89).astype(np.float32)
    w["7.bias"][u] = np.float32(3*c122 - nu*c89 - off)
np.savez(dst, **w)
print("saved", dst)
