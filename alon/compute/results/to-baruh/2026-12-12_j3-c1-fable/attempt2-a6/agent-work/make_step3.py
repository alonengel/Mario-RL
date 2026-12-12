"""Step 3: dead hidden unit 2 becomes 'a tall pipe is close ahead (about 20-60 px): keep A held'."""
import numpy as np, torch, sys
sys.path.insert(0, ".")
from mario_tool import forward
w = dict(np.load("log/steps/02/network.npz"))
H = 2
def idx(ch, row, col): return ch * 49 + row * 7 + col
print("unit", H, "old row norm", np.linalg.norm(w["7.weight"][H]), "old bias", w["7.bias"][H], "old W9", w["9.weight"][:, H])
w["7.weight"][H, :] = 0.0
w["7.weight"][H, idx(22, 5, 5)] = 1.0   # pipe's left edge at picture columns 50-58
w["7.weight"][H, idx(60, 5, 5)] = 1.0   # ... 52-60
w["7.weight"][H, idx(62, 4, 4)] = 1.0   # ... 48-54
w["7.weight"][H, idx(22, 5, 4)] = 0.5   # ... 44-48 (half weight: this is also where Mario stands when stuck at the pipe)
w["7.weight"][H, idx(7, 5, 3)] = 0.5    # ... 44-50 (half weight, same reason)
w["7.bias"][H] = -0.3
w["9.weight"][0, H] = 0.0
w["9.weight"][1, H] = 2.5
for k in w: assert w[k].dtype == np.float32
np.savez("work/step3.npz", **w)
t = np.load("log/calls/002/trace.npz"); valid = np.load("work/feats_002.npz")["valid"]
pic = t["picture"]; n = len(pic)
st = np.stack([pic[i-3:i+1] if i >= 3 else np.repeat(pic[i:i+1], 4, 0) for i in range(n)])
tw = {k: torch.from_numpy(v) for k, v in w.items()}
with torch.no_grad():
    q = torch.cat([forward(tw, torch.from_numpy(st[s:s+1024]))[0] for s in range(0, n, 1024)]).numpy()
dq_new = q[:, 1] - q[:, 0]; dq_old = t["q"][:, 1] - t["q"][:, 0]
x = t["x_before"]; ch = np.abs(dq_new - dq_old) > 0.05
print("frames changed by > 0.05:", (ch & valid).sum(), "of", valid.sum())
print("x-hist of changed frames:", {int(k): int(v) for k, v in zip(*np.unique(x[ch & valid] // 100 * 100, return_counts=True))})
print("max change:", (dq_new - dq_old)[valid].max(), "min change:", (dq_new - dq_old)[valid].min())
fl = ((dq_new > 0) != (dq_old > 0)) & valid
print("decisions flipped:", fl.sum(), " walk->jump:", ((dq_new > 0) & (dq_old <= 0) & valid).sum(), "x-hist:", {int(k): int(v) for k, v in zip(*np.unique(x[fl] // 50 * 50, return_counts=True))})
