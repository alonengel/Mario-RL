"""Quick look at data shapes and sanity checks (unit-atlas-C)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import ROOT, load_trace, load_weights, cached_features, stack_index  # noqa: E402

t, res = load_trace(0)
for k, v in t.items():
    print(k, v.shape, v.dtype)
print("result keys:", list(res.keys()))
print(res["episodes"][:3])
rows, feat = cached_features(0)
print("feat", feat.shape, feat.dtype, "rows", rows.shape, rows[:5])
w = load_weights(ROOT / "base.npz")
alive = np.load(ROOT / "work" / "alive_units.npy")
print("alive", len(alive), alive.tolist())
U = [129, 335, 349, 367, 471, 343, 79, 170, 389, 92, 310, 411, 213, 227, 429, 15, 89, 370, 329, 510, 298, 26]
print("all mine alive:", all(u in alive for u in U), len(U))
# check cached features reproduce hidden for my units
W7, b7 = w["7.weight"], w["7.bias"]
z = feat.astype(np.float32) @ W7[U].T + b7[U]
h = np.maximum(z, 0)
hr = t["hidden"][rows][:, U].astype(np.float32)
print("max err", np.abs(h - hr).max())
print("b7 of my units:", np.round(b7[U], 3).tolist())
print("feat mean", feat.astype(np.float32).mean(), "frac>0", (feat > 0).mean())
idx, valid, pos = stack_index(t)
print("valid", valid.sum())
q = t["q"]
qmax = q.max(1)
print("low rows", (qmax <= 5).sum(), "high rows", (qmax > 50).sum(), "mid", ((qmax > 5) & (qmax <= 50)).sum())
print("low rows in cache", (qmax[rows] <= 5).sum(), "high", (qmax[rows] > 50).sum())
ep = t["episode"]
for r in res["episodes"]:
    if r["end"] == "time_limit":
        print("timeout ep", r["episode"], "len", r["length"], "maxx", r["max_x"])
