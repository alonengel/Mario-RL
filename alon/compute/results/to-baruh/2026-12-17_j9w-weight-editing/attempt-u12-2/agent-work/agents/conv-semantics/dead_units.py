"""Dead hidden units: pre-activation stats, row norms, W9 columns -> candidates for repurposing."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=3, suppress=True, linewidth=220)
d = load()
W7, b7, W9 = d["W7"], d["b7"], d["W9"]
feat = d["feat"]
H = d["hidden"].astype(np.float32)
dead = np.flatnonzero(~(H > 0).any(0))
pre_max = np.full(512, -np.inf)
pre_mean = np.zeros(512)
for s in range(0, len(feat), 2048):
    P = feat[s:s + 2048].astype(np.float32) @ W7.T + b7
    pre_max = np.maximum(pre_max, P.max(0))
    pre_mean += P.sum(0)
pre_mean /= len(feat)
rn = np.linalg.norm(W7, axis=1)
wn = np.linalg.norm(W9, axis=0)
print("dead units:", len(dead))
print("dead: row-norm percentiles", np.percentile(rn[dead], [0, 10, 50, 90, 100]).round(3),
      " W9-col-norm percentiles", np.percentile(wn[dead], [0, 10, 50, 90, 100]).round(3))
print("dead: max pre-activation over all states, percentiles", np.percentile(pre_max[dead], [0, 10, 50, 90, 100]).round(2))
print("dead: b7 percentiles", np.percentile(b7[dead], [0, 10, 50, 90, 100]).round(3))
o = dead[np.argsort(rn[dead])]
print("\n10 dead units with the smallest 7.weight row norm: unit, row norm, b7, max pre-act, mean pre-act, |W9 col|, W9 col")
for h in o[:10]:
    print(f"  {h:3d} rn {rn[h]:.3f} b7 {b7[h]:+.3f} max_pre {pre_max[h]:+7.2f} mean_pre {pre_mean[h]:+7.2f} |W9| {wn[h]:.3f}  {W9[:, h]}")
print("\nalive: row-norm percentiles", np.percentile(rn[np.setdiff1d(np.arange(512), dead)], [0, 50, 100]).round(3))
np.savez(ME / "dead_info.npz", dead=dead, rn=rn, wn=wn, pre_max=pre_max, pre_mean=pre_mean)
