"""Pre-activation distribution of given units by situation (call 000). python preact_dist.py 349 367 ..."""
import sys

import numpy as np

from common import ROOT, cached_features, load_trace, load_weights

units = [int(u) for u in sys.argv[1:]]
w = load_weights(ROOT / "base.npz")
rows, f = cached_features(0)
t, _ = load_trace(0)
sub = np.load(ROOT / "work/analysis/low-regime/sub.npy", allow_pickle=True)[rows]
phase = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"][rows]
x = t["x_before"][rows]
qmax = t["q"][rows].max(1)
pre = f.astype(np.float32) @ w["7.weight"][units].T + w["7.bias"][units]
PIPES = np.array([594, 722, 898])
dist = (PIPES[None] - x[:, None]).astype(float)
dist[dist < -8] = 1e9
dpipe = dist.min(1)  # px to the next block point ahead (or just past it)
groups = {
    "LOW edge": (qmax <= 5) & (sub == "edge"),
    "LOW pipe base": (qmax <= 5) & (sub == "pipe"),
    "LOW retreat-move": (qmax <= 5) & (sub == "retreat-move"),
    "LOW other(arrive)": (qmax <= 5) & (sub == "other"),
    "MID/HIGH d<=8": (qmax > 5) & (dpipe <= 8),
    "MID/HIGH d 8-24": (qmax > 5) & (dpipe > 8) & (dpipe <= 24),
    "MID/HIGH d 24-48": (qmax > 5) & (dpipe > 24) & (dpipe <= 48),
    "MID/HIGH d 48-96": (qmax > 5) & (dpipe > 48) & (dpipe <= 96),
    "MID/HIGH far": (qmax > 5) & (dpipe > 96),
    "MID/HIGH UP rows": (qmax > 5) & (phase == 1),
}
for i, u in enumerate(units):
    print(f"unit {u} pre-activation percentiles p5 / p25 / p50 / p75 / p95 / max")
    for name, m in groups.items():
        if m.any():
            v = pre[m, i]
            print(f"  {name:20s} n={m.sum():5d}  " + " ".join(f"{p:6.1f}" for p in np.percentile(v, [5, 25, 50, 75, 95])) + f"  {v.max():6.1f}")
