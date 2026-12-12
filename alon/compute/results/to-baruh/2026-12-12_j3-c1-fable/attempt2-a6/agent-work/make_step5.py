"""Step 5: make the 'pit is still far' unit (hidden unit 0, step 1) stronger: output weight -5 -> -8."""
import numpy as np, torch, sys
sys.path.insert(0, ".")
from mario_tool import forward
w = dict(np.load("log/steps/04/network.npz"))
print("unit 0 output weights before:", w["9.weight"][:, 0])
w["9.weight"][1, 0] = -8.0
for k in w: assert w[k].dtype == np.float32
np.savez("work/step5.npz", **w)
t = np.load("log/calls/004/trace.npz"); valid = np.load("work/feats_004.npz")["valid"]
x = t["x_before"]; ep = t["episode"]; H = t["hidden"].astype(np.float32); r = t["random"]
d_old = t["q"][:, 1] - t["q"][:, 0]; d_new = d_old - 3.0 * H[:, 0]
fl = np.flatnonzero((d_old > 0) & (d_new <= 0) & valid)
print("decisions that flip from jump to walk:", len(fl))
for i in fl: print(f"   ep{ep[i]:2d} x{x[i]} unit {H[i,0]:.2f} dq {d_old[i]:+.2f} -> {d_new[i]:+.2f} {'(random action anyway)' if r[i] else ''}")
