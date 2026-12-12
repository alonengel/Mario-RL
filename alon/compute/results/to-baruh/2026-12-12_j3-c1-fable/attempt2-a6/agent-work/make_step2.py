"""Step 2: dead hidden unit 1 becomes 'a pit is just behind Mario (left part of the screen) -> do not press A'."""
import numpy as np, torch, sys
sys.path.insert(0, ".")
from mario_tool import forward
w = dict(np.load("log/steps/01/network.npz"))
H = 1
def idx(ch, row, col): return ch * 49 + row * 7 + col
print("unit", H, "old row norm", np.linalg.norm(w["7.weight"][H]), "old bias", w["7.bias"][H], "old W9", w["9.weight"][:, H])
w["7.weight"][H, :] = 0.0
for ch in (40, 43):                     # the same pit detectors as step 1, now in the two left-most columns
    w["7.weight"][H, idx(ch, 6, 0)] = 1.0
    w["7.weight"][H, idx(ch, 6, 1)] = 1.0
w["7.bias"][H] = -0.3
w["9.weight"][0, H] = 0.0
w["9.weight"][1, H] = -4.0
for k in w: assert w[k].dtype == np.float32
np.savez("work/step2.npz", **w)
# sanity check on the frames recorded in step 1 (call 001)
t = np.load("log/calls/001/trace.npz"); valid = np.load("work/feats_001.npz")["valid"]
pic = t["picture"]; n = len(pic)
st = np.stack([pic[i-3:i+1] if i >= 3 else np.repeat(pic[i:i+1], 4, 0) for i in range(n)])
tw = {k: torch.from_numpy(v) for k, v in w.items()}
with torch.no_grad():
    q = torch.cat([forward(tw, torch.from_numpy(st[s:s+1024]))[0] for s in range(0, n, 1024)]).numpy()
dq_new = q[:, 1] - q[:, 0]; dq_old = t["q"][:, 1] - t["q"][:, 0]
x = t["x_before"]; ch = np.abs(dq_new - dq_old) > 0.05
print("frames changed by > 0.05:", (ch & valid).sum(), "of", valid.sum())
print("x-hist of changed frames:", {int(k): int(v) for k, v in zip(*np.unique(x[ch & valid] // 50 * 50, return_counts=True))})
print("decisions flipped:", ((dq_new > 0) != (dq_old > 0))[valid].sum(), " jump->walk:", ((dq_new <= 0) & (dq_old > 0))[valid].sum())
