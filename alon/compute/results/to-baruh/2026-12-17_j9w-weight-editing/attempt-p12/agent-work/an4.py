import numpy as np, json, sys, os
CALL = os.environ.get("CALL", "000")
t = np.load(f"log/calls/{CALL}/trace.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
x0 = int(sys.argv[1]); x1 = int(sys.argv[2])
eps = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(30)
for e in eps:
    m = np.flatnonzero((ep == e))
    xx = x[m]
    # first index where x>=x0, first index where x>=x1
    i0 = np.argmax(xx >= x0) if (xx >= x0).any() else None
    if i0 is None: continue
    i1 = np.argmax(xx >= x1) if (xx >= x1).any() else len(m) - 1
    i1 = min(i1, i0 + 60)
    print(f"ep{e:2d}:", " ".join(f"{x[i]}:{a[i]}{'*' if r[i] else ''}" for i in m[i0:i1 + 1]))
