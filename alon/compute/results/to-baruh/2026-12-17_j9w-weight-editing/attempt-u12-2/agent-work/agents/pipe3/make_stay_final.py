"""Build the proposed E-STAY edit (and a scaled, functionally identical variant with smaller L2 size).
New unit D (dead in baseline) = relu( s * (z379 + z367 - 16) ),  W9[R+A, D] = 1.5 / s,  all other W9[:, D] = 0.
z_u = pre-activation of existing hidden unit u (7.weight[u] @ feat + 7.bias[u]).
python make_stay_final.py OUT.npz D S [BASE_NPZ]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
out, D, s = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
basefile = sys.argv[4] if len(sys.argv) > 4 else "base.npz"
w = {k: v.copy() for k, v in dict(np.load(ROOT / basefile)).items()}
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
assert not (t["hidden"][:, D] > 0).any(), "unit D is not dead in the baseline trace"
THETA, DELTA, RA = 16.0, 1.5, 2
w["7.weight"][D] = (s * (w["7.weight"][379].astype(np.float64) + w["7.weight"][367].astype(np.float64))).astype(np.float32)
w["7.bias"][D] = np.float32(s * (float(w["7.bias"][379]) + float(w["7.bias"][367]) - THETA))
w["9.weight"][:, D] = 0.0
w["9.weight"][RA, D] = np.float32(DELTA / s)
for k in w:
    w[k] = w[k].astype(np.float32)
np.savez(ROOT / out, **w)
print(f"wrote {out}: unit {D} = relu({s} * (z379 + z367 - {THETA})), W9[R+A={RA},{D}] = {DELTA / s:.4f}")
