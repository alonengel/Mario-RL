import numpy as np, sys
t = dict(np.load("log/calls/000/trace.npz"))
z = np.load("work/feats_000.npz"); idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
pos = {i: k for k, i in enumerate(idx)}
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; rnd = t["random"]
feet = np.load("work/feet_000.npy")
lo, hi = int(sys.argv[2]), int(sys.argv[3])
for e in [int(s) for s in sys.argv[1].split(",")]:
    print(f"ep {e}:")
    for i in np.flatnonzero((ep == e) & (x >= lo) & (x <= hi)):
        if i not in pos: continue
        v = Fe[pos[i], 40, 6, :]
        print(f"   x {x[i]:5d} {'R' if rnd[i] else ' '}a{a[i]} dq {dq[i]:+5.2f} feet {feet[i]:3.0f}  F40 r6: " + " ".join(f"{u:4.2f}" for u in v))
