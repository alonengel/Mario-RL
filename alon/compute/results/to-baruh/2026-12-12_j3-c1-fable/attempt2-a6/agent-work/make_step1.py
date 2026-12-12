"""Step 1: turn dead hidden unit 0 into a hand-built 'pit is still far ahead -> do not press A' unit."""
import numpy as np, torch, sys
sys.path.insert(0, ".")
from mario_tool import forward
w = dict(np.load("base.npz"))
H = 0                                   # a dead unit: tiny weights, never matters
def idx(ch, row, col): return ch * 49 + row * 7 + col
print("unit", H, "old row norm", np.linalg.norm(w["7.weight"][H]), "old bias", w["7.bias"][H], "old W9", w["9.weight"][:, H])
w["7.weight"][H, :] = 0.0
for ch in (40, 43):                     # pit detectors, bottom feature row, two right-most columns
    w["7.weight"][H, idx(ch, 6, 6)] = 1.0
    w["7.weight"][H, idx(ch, 6, 5)] = 1.0
w["7.weight"][H, idx(37, 6, 6)] = -3.5  # pit's far edge already well inside the screen -> pit is near -> switch off
w["7.bias"][H] = -0.4                   # ignore the weak response these channels give to a pipe at the screen edge
w["9.weight"][0, H] = 0.0
w["9.weight"][1, H] = -5.0              # active unit lowers Q[1] - Q[0]
for k in w: assert w[k].dtype == np.float32
np.savez("work/step1.npz", **w)
# sanity check on the recorded baseline frames
t = np.load("log/calls/000/trace.npz"); valid = np.load("work/feats_000.npz")["valid"]
pic = t["picture"]; n = len(pic)
st = np.stack([pic[max(i-3, 0):i+1] if i >= 3 else np.repeat(pic[i:i+1], 4, 0) for i in range(n)])
tw = {k: torch.from_numpy(v) for k, v in w.items()}
with torch.no_grad():
    q, h = forward(tw, torch.from_numpy(st))
q = q.numpy(); dq_new = q[:, 1] - q[:, 0]; dq_old = t["q"][:, 1] - t["q"][:, 0]
x = t["x_before"]; ch = np.abs(dq_new - dq_old) > 0.05
print("frames changed by > 0.05:", (ch & valid).sum(), "of", valid.sum())
print("x-hist of changed frames:", {int(k): int(v) for k, v in zip(*np.unique(x[ch & valid] // 50 * 50, return_counts=True))})
print("max |change| where new unit is silent:", np.abs(dq_new - dq_old)[valid & (h.numpy()[:, H] == 0)].max())
print("decisions flipped:", ((dq_new > 0) != (dq_old > 0))[valid].sum(), " jump->walk:", ((dq_new <= 0) & (dq_old > 0))[valid].sum())
