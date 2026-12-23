import sys, numpy as np
sys.path.insert(0, "work")
from util import *
call, e, s0, s1, stride = (int(a) for a in sys.argv[1:6])
t = load_trace(call)
m = np.flatnonzero((t["episode"] == e) & (t["step"] >= s0) & (t["step"] < s1))[::stride]
print("steps", t["step"][m].tolist())
print("x", t["x_before"][m].tolist())
print("act", t["action"][m].tolist())
save_png(sys.argv[6], sheet(t["picture"][m], cols=8, scale=3))
