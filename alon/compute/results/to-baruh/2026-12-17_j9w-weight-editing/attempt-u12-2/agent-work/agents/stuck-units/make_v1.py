"""Write the proposed W9-only edit (V1) and verify it with mario_tool.forward() on recorded 4-frame stacks.
V1: W9[2 (R+A), h] += 0.05 for h in {322, 349, 367, 379}."""
import sys
import numpy as np
import torch
from common import ROOT, OUT, NAMES

sys.path.insert(0, str(ROOT))
from mario_tool import forward, read_npz  # forward() only, allowed for analysis

base = read_npz(ROOT / "base.npz")
w = {k: v.copy() for k, v in base.items()}
for h in (322, 349, 367, 379):
    w["9.weight"][2, h] = np.float32(w["9.weight"][2, h] + np.float32(0.05))
assert all(v.dtype == np.float32 for v in w.values())
np.savez(OUT / "v1_RA_delta0.05.npz", **w)
diff = {k: int((w[k] != base[k]).sum()) for k in w}
print("changed weights per array:", {k: v for k, v in diff.items() if v})
print("new W9[R+A, units]:", {h: float(w['9.weight'][2, h]) for h in (322, 349, 367, 379)},
      " old:", {h: float(base['9.weight'][2, h]) for h in (322, 349, 367, 379)})

# verify with forward() on the exact 4-frame stacks of the trace
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
f = np.load(ROOT / "work" / "cache" / "feat000.npz")
idx, exact = f["idx"], f["exact"]
pic = t["picture"]
q_rec = t["q"]
tw_b = {k: torch.from_numpy(v.copy()) for k, v in base.items()}
tw_n = {k: torch.from_numpy(v.copy()) for k, v in w.items()}
rows = np.flatnonzero(exact)
torch.set_num_threads(4)
qb_all, qn_all = [], []
with torch.no_grad():
    for s in range(0, len(rows), 1024):
        b = torch.from_numpy(pic[idx[rows[s:s + 1024]]])
        qb_all.append(forward(tw_b, b)[0].numpy())
        qn_all.append(forward(tw_n, b)[0].numpy())
qb, qn = np.concatenate(qb_all), np.concatenate(qn_all)
print("max |forward(base) - recorded q| on exact rows: %.2e" % np.abs(qb - q_rec[rows]).max())
mq = q_rec[rows].max(1)
gb, gn = qb.argmax(1), qn.argmax(1)
for nm, m in (("stuck", mq < 5), ("inter", (mq >= 5) & (mq <= 40)), ("normal", mq > 40)):
    print(f"  forward() check {nm}: n={m.sum()} greedy changed {(gb[m] != gn[m]).sum()}  new greedy R+A frac {(gn[m] == 2).mean():.3f}")
