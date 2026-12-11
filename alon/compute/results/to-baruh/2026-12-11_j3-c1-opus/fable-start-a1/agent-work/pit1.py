import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
call = sys.argv[1]; lo, hi = int(sys.argv[2]), int(sys.argv[3])
t = load_call(call); y = np.load(f"work/y_{call}.npy")
d = t["q"][:,1]-t["q"][:,0]
for r in t["res"]["episodes"]:
    e = r["episode"]
    idx = np.where((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))[0]
    if len(idx) == 0: continue
    print(f"ep{e:2d} max{r['max_x']:5d}")
    print("   x: " + " ".join(f"{t['x_before'][i]:5d}" for i in idx))
    print("   y: " + " ".join(f"{y[i]:5.0f}" for i in idx))
    print("   d: " + " ".join(f"{d[i]:+5.1f}" for i in idx))
    print("   a: " + " ".join(f"{('J' if t['action'][i] else '.')+('*' if t['random'][i] else ''):>5s}" for i in idx))
