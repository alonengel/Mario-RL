import sys
from pathlib import Path
sys.path.insert(0, str(Path("work/scripts").resolve()))
import numpy as np
from common import load_trace, load_weights, cached_features, NAMES, ROOT

t, res = load_trace(0)
for k, v in t.items():
    print(k, v.shape, v.dtype)
w = load_weights(ROOT / "base.npz")
rows, feat = cached_features(0)
print("rows", rows.shape, "feat", feat.shape, feat.dtype)
W7, b7 = w["7.weight"], w["7.bias"]
h = t["hidden"].astype(np.float32)
# sanity: reproduce hidden from features
pre = feat.astype(np.float32) @ W7.T + b7
rec = np.maximum(pre, 0)
err = np.abs(rec - h[rows]).max()
print("max abs err hidden recon", err)
alive = np.load("work/alive_units.npy")
print("alive", len(alive), alive)
units = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
print("all mine alive:", all(u in alive for u in units))
x = t["x_before"]
print("x range", x.min(), x.max())
q = t["q"]; qmax = q.max(1)
print("low rows", (qmax <= 5).sum(), "high rows", (qmax > 50).sum(), "mid", ((qmax > 5) & (qmax <= 50)).sum())
# active per decision
print("mean #active units per row", (h > 0).sum(1).mean())
