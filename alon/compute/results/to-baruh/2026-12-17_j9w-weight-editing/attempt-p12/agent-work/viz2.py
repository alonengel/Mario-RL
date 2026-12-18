import numpy as np, sys
sys.path.insert(0, "work")
from viz import write_png, strip
call, e, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
stepby = int(sys.argv[5]) if len(sys.argv) > 5 else 1
cols = int(sys.argv[6]) if len(sys.argv) > 6 else 4
scale = int(sys.argv[7]) if len(sys.argv) > 7 else 5
t = np.load(f"log/calls/{call}/trace.npz")
m = (t["episode"] == e) & (t["step"] >= s0) & (t["step"] <= s1)
idx = np.flatnonzero(m)[::stepby]
pics = t["picture"][idx]
print("steps", t["step"][idx], "x", t["x_before"][idx], "a", t["action"][idx])
write_png(f"work/v_{call}_{e}_{s0}_{s1}.png", strip(pics, scale=scale, cols=cols))
