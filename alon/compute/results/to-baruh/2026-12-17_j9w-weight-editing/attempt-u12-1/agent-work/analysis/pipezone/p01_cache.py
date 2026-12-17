"""Exact forward() of 4 networks (base, try1, E1only, C1only) on every valid row of a call.
Writes cache_CALL.npz: rows, Q_<name> (n,12) float32, H_try1 (n,512) float16, H_base (n,512) float16.
Usage: python p01_cache.py CALL"""
import sys
import numpy as np
from pzc import load, variants, valid_rows, obs_for, qh, HERE

call = int(sys.argv[1])
res, tr, z = load(call)
rows = valid_rows(tr)
obs = obs_for(tr, rows)
out = {"rows": rows}
for name, w in variants().items():
    q, h = qh(w, obs)
    out[f"Q_{name}"] = q.astype(np.float32)
    if name in ("try1", "base"):
        out[f"H_{name}"] = h.astype(np.float16)
    print(name, q.shape)
# check against the recorded q for the network that played
played = "base" if call == 0 else "try1"
d = np.abs(out[f"Q_{played}"] - tr["q"][rows]).max()
print(f"max |Q_{played} - recorded q| = {d:.2e}; argmax agreement",
      (out[f"Q_{played}"].argmax(1) == tr["q"][rows].argmax(1)).mean())
np.savez_compressed(HERE / f"cache_{call:03d}.npz", **out)
