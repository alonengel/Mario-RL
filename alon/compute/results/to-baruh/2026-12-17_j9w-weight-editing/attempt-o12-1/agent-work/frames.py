import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from png import write_png, montage
call, e, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
ncol = int(sys.argv[6]) if len(sys.argv) > 6 else 6
out = sys.argv[7] if len(sys.argv) > 7 else f"work/img_{call}_{e}_{lo}_{hi}.png"
t, r = load_trace(call)
idx = [i for i in np.flatnonzero(t["episode"] == e) if lo <= t["step"][i] <= hi][::every]
frames = [t["picture"][i] for i in idx]
for k, i in enumerate(idx):
    print(k, "step", t["step"][i], "x", t["x_before"][i], "a", NAMES[t["action"][i]], "rand" if t["random"][i] else "")
write_png(out, montage(frames, ncol, scale=3))
print(out)
