"""Cache conv features and Linear-7 pre-activations for one call (offline, never plays).

Usage (from <packet>):  python work/analysis/units/u00_cache.py [CALL]
Writes work/analysis/units/cache_CALL.npz with
  rows  : trace rows whose 4 pictures are all recorded (valid rows)
  feat  : (n, 3136) float16 conv features of those rows (input of Linear 7)
  pre   : (n, 512) float32 Linear-7 pre-activations (before ReLU), computed from float32 features
Checks: relu(pre) vs recorded hidden, and Q = relu(pre) @ W9.T + b9 vs recorded q.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, valid_rows, obs_for, features, base  # noqa: E402

call = int(sys.argv[1]) if len(sys.argv) > 1 else 0
t0 = time.time()
res, tr = load_call(call)
w = base()
rows = valid_rows(tr)
obs = obs_for(tr, rows)
feat = features(w, obs)
print("features", feat.shape, f"{time.time()-t0:.1f}s", "max", feat.max(), "frac zero", (feat == 0).mean())
with torch.no_grad():
    pre = F.linear(torch.from_numpy(feat), torch.from_numpy(w["7.weight"]), torch.from_numpy(w["7.bias"]))
    h = F.relu(pre)
    q = F.linear(h, torch.from_numpy(w["9.weight"]), torch.from_numpy(w["9.bias"])).numpy()
pre = pre.numpy()
h = h.numpy()
dh = np.abs(h - tr["hidden"][rows].astype(np.float32)).max()
dq = np.abs(q - tr["q"][rows]).max()
agree = (q.argmax(1) == tr["q"][rows].argmax(1)).mean()
print(f"max |dHidden| {dh:.4g}  max |dQ| {dq:.4g}  argmax agreement {agree:.5f}")
np.savez(HERE / f"cache_{call:03d}.npz", rows=rows, feat=feat.astype(np.float16), pre=pre.astype(np.float32))
print("wrote", HERE / f"cache_{call:03d}.npz", f"{time.time()-t0:.1f}s")
