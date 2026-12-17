"""Temporal structure of the first conv layer (protected; read-only): how each of the 32 filters weighs the 4 stacked
pictures (oldest k=0 .. newest k=3). Statistics of the weights only."""
import numpy as np
from ld_common import load_weights, ROOT

w = load_weights(ROOT / "base.npz")
W0 = w["0.weight"].astype(np.float64)  # (32, 4, 8, 8)
print("filter | L2 norm per frame (old->new) | DC sum per frame | corr(frame k, newest) | 'change' share")
for f in range(32):
    n = np.sqrt((W0[f] ** 2).sum((1, 2)))
    dc = W0[f].sum((1, 2))
    cor = [np.corrcoef(W0[f, k].ravel(), W0[f, 3].ravel())[0, 1] for k in range(4)]
    mean_k = W0[f].mean(0)
    dev = W0[f] - mean_k[None]
    share = np.sqrt((dev ** 2).sum()) / np.sqrt((W0[f] ** 2).sum())
    print(f"  f{f:2d} | " + " ".join(f"{v:5.2f}" for v in n) + " | " + " ".join(f"{v:6.2f}" for v in dc) +
          " | " + " ".join(f"{v:5.2f}" for v in cor) + f" | {share:.2f}")
