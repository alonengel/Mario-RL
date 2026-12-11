import numpy as np, json, sys
call = sys.argv[1]
eps = [int(s) for s in sys.argv[2].split(",")]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 30
t = np.load(f"log/calls/{call}/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; rnd = t["random"]
dq = q[:, 1] - q[:, 0]
for e in eps:
    idx = np.flatnonzero(ep == e)[-n:]
    s = " ".join(f"{x[i]}:{'R' if rnd[i] else ''}{a[i]}({dq[i]:+.2f})" for i in idx)
    print(f"ep {e}: {s}\n")
