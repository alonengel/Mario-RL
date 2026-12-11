import numpy as np, sys
call = sys.argv[1]; wpath = sys.argv[2]
w = dict(np.load(wpath)); t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
idx = z["idx"]; Fe = z["F"].astype(np.float32); pos = {i: k for k, i in enumerate(idx)}
feet = np.load(f"work/feet_{call}.npy"); E = np.load(f"work/enemy_{call}.npy")
x = t["x_before"]; ep = t["episode"]; a = t["action"]; rnd = t["random"]; q = t["q"]; dq = q[:, 1] - q[:, 0]
for e in [int(s) for s in sys.argv[3].split(",")]:
    print(f"ep {e}:")
    for i in np.flatnonzero((ep == e) & (x >= int(sys.argv[4])) & (x <= int(sys.argv[5]))):
        if i not in pos: continue
        h = np.maximum(Fe[pos[i]] @ w["7.weight"].T + w["7.bias"], 0)
        print(f"   x {x[i]} {'R' if rnd[i] else ' '}a{a[i]} dq {dq[i]:+5.2f} feet {feet[i]:3.0f} E {E[i]:3.0f} | W {h[285]:.2f} A {h[59]:.2f} B {h[76]:.2f}")
