import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from png import write_png, montage
# usage: call ep step1,step2,... scale out
call, e = sys.argv[1], int(sys.argv[2])
steps = [int(s) for s in sys.argv[3].split(",")]
scale = int(sys.argv[4]); out = sys.argv[5]
t, r = load_trace(call)
m = t["episode"] == e
frames = []
for s in steps:
    i = np.flatnonzero(m & (t["step"] == s))[0]
    frames.append(t["picture"][i])
    print(s, t["x_before"][i], NAMES[t["action"][i]])
write_png(out, montage(frames, len(frames), scale=scale))
