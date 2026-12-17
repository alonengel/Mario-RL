"""goomba1: (1) write the proposed edited network to work/agents/goomba1/goomba1_rab122.npz (W9[R+A+B,122] -= 0.18);
(2) verify with mario_tool.forward() (exact computation, rebuilt 4-frame stacks) the greedy actions at key recorded states
for base vs edited; (3) argmax agreement of cached-feature Q with the trace on exact rows."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from mario_tool import forward, read_npz  # forward() only, allowed for analysis

NAMES = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
OUT = ROOT / "work" / "agents" / "goomba1"
base = read_npz(ROOT / "base.npz")
edit = {k: v.copy() for k, v in base.items()}
edit["9.weight"][4, 122] = np.float32(edit["9.weight"][4, 122] - np.float32(0.18))
assert all(edit[k].dtype == np.float32 for k in edit)
np.savez(OUT / "goomba1_rab122.npz", **edit)
d = {k: np.abs(edit[k] - base[k]).sum() for k in edit}
print("written goomba1_rab122.npz; changed arrays:", {k: float(v) for k, v in d.items() if v > 0},
      "W9[4,122]: %.4f -> %.4f" % (base["9.weight"][4, 122], edit["9.weight"][4, 122]))

t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ep, step, pic, q = t["episode"], t["step"], t["picture"], t["q"]
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
idx, exact = F["idx"], F["exact"]
tb = {k: torch.from_numpy(v.copy()) for k, v in base.items()}
te = {k: torch.from_numpy(v.copy()) for k, v in edit.items()}
items = [(11, 35), (11, 36), (16, 46), (16, 47), (8, 41), (8, 42), (27, 41), (27, 42), (0, 44), (0, 45), (7, 30), (7, 31),
         (2, 61), (9, 41), (19, 36), (10, 54), (1, 41), (22, 42)]
with torch.no_grad():
    for e, s in items:
        i = int(np.flatnonzero((ep == e) & (step == s))[0])
        x = torch.from_numpy(pic[idx[i]][None])
        qb = forward(tb, x)[0][0].numpy()
        qe = forward(te, x)[0][0].numpy()
        print(f"ep {e:2d} s{s:3d} exact {bool(exact[i])}: trace greedy {NAMES[int(q[i].argmax())]:>3s} | forward base {NAMES[int(qb.argmax())]:>3s} "
              f"| edited {NAMES[int(qe.argmax())]:>3s} (edited top2 margin {np.sort(qe)[-1] - np.sort(qe)[-2]:.2f}; "
              f"Q[Rab]-Q[Rb] base {qb[4] - qb[3]:+.2f} edited {qe[4] - qe[3]:+.2f})")
# (3) agreement of cached-feature Q with trace
w0 = {k: v.astype(np.float32) for k, v in base.items()}
qq = np.zeros((len(ep), 12), np.float32)
for s in range(0, len(ep), 2048):
    f = F["feat"][s:s + 2048].astype(np.float32)
    qq[s:s + 2048] = np.maximum(f @ w0["7.weight"].T + w0["7.bias"], 0) @ w0["9.weight"].T + w0["9.bias"]
agree = qq.argmax(1) == q.argmax(1)
srt = np.sort(q, 1)
gapq = srt[:, -1] - srt[:, -2]
print("cached-feature argmax agreement on exact rows: %.4f; disagreements: %d, all with trace top-2 gap < %.3f" % (
    agree[exact].mean(), (~agree & exact).sum(), gapq[~agree & exact].max() if (~agree & exact).any() else 0))
