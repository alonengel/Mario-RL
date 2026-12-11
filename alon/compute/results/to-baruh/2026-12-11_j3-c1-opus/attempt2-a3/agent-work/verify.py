"""Run the exact network (mario_tool.forward) of an edited npz on the recorded 4-picture stacks of a call and report
which recorded decisions would change (only the first changed decision of an episode is a real prediction;
later states would differ in a new game).  usage: verify.py EDITED.npz CALL
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (README: forward() is fine)

wfile, call = sys.argv[1], int(sys.argv[2])
t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
ep, pics, x = t["episode"], t["picture"], t["x_before"]
N = len(ep)
ok = np.array([i >= 3 and ep[i] == ep[i - 3] for i in range(N)])
idx = np.flatnonzero(ok)
stack = np.stack([pics[idx - 3], pics[idx - 2], pics[idx - 1], pics[idx]], axis=1)
new = {k: torch.from_numpy(v) for k, v in np.load(wfile).items()}
old = {k: torch.from_numpy(v) for k, v in np.load(ROOT / "log" / "calls" / f"{call:03d}" / "weights.npz").items()}
with torch.no_grad():
    qn = torch.cat([forward(new, torch.from_numpy(stack[s:s + 1024]))[0] for s in range(0, len(idx), 1024)]).numpy()
    qo = torch.cat([forward(old, torch.from_numpy(stack[s:s + 1024]))[0] for s in range(0, len(idx), 1024)]).numpy()
print("check old q vs trace: max diff %.5f" % np.abs(qo - t["q"][idx]).max())
dqo, dqn = qo[:, 1] - qo[:, 0], qn[:, 1] - qn[:, 0]
an, ao = (dqn > 0).astype(int), (dqo > 0).astype(int)
ch = np.flatnonzero(an != ao)
print(f"changed greedy decisions: {len(ch)} of {len(idx)}  (J->0: {np.sum((ao == 1) & (an == 0))}, 0->J: {np.sum((ao == 0) & (an == 1))})")
first = {}
for j in ch:
    e = ep[idx[j]]
    if e not in first:
        first[e] = j
print("first changed decision per episode (x, old dq -> new dq):")
for e, j in sorted(first.items()):
    print(f"  ep{e:2d} x{x[idx[j]]:5d} {dqo[j]:+.2f} -> {dqn[j]:+.2f}")
far = np.abs(dqn - dqo) > 1e-3
print("states where dq moved at all:", far.sum(), " x range:", (x[idx[far]].min(), x[idx[far]].max()) if far.any() else None)
