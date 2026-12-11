import numpy as np
for call in ("000", "002"):
    t = dict(np.load(f"log/calls/{call}/trace.npz")); z = np.load(f"work/feats_{call}.npz")
    idx = z["idx"]; Fe = z["F"].astype(np.float32).reshape(-1, 64, 7, 7)
    x = t["x_before"][idx]; ep = t["episode"][idx]; q = t["q"][idx]; dq = q[:, 1] - q[:, 0]
    m = (x >= 995) & (x <= 1016)
    print(f"call {call}: x 995-1016: F40 c6 values when dq>-0.3 (potential hops):")
    for i in np.flatnonzero(m & (dq > -0.3)):
        print(f"   ep {ep[i]:2d} x {x[i]} dq {dq[i]:+.2f} c6 {Fe[i,40,6,6]:.2f} c5 {Fe[i,40,6,5]:.2f}")
