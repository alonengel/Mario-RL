import numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz"))
f = dict(np.load(ROOT / "work/feat_000.npz"))
F_ = f["feat"][f["ok"]]
pre = F_ @ w["7.weight"].T + w["7.bias"]
mx = pre.max(0)
dead = np.flatnonzero(mx <= 0)
print("dead units (never > 0 on", len(F_), "states):", len(dead))
rn = np.linalg.norm(w["7.weight"], axis=1)
d = w["9.weight"][1] - w["9.weight"][0]
for u in dead[np.argsort(rn[dead])][:15]:
    print(f" u{u:3d} max pre {mx[u]:+.2f} mean pre {pre[:, u].mean():+.2f} sd {pre[:, u].std():.2f} rownorm {rn[u]:.2f} b7 {w['7.bias'][u]:+.3f} W9 ({w['9.weight'][0, u]:+.3f},{w['9.weight'][1, u]:+.3f}) d {d[u]:+.3f}")
