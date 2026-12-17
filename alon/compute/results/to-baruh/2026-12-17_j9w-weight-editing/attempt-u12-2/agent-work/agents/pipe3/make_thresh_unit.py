"""Build an edit that turns a dead hidden unit D into a thresholded copy of a live unit S:
  W7[D] = W7[S], b7[D] = b7[S] - THETA, W9[:, D] = 0 except W9[A, D] = DELTA for each listed action A.
python make_thresh_unit.py OUT.npz S D THETA DELTA A1[,A2..] [extra specs for make_edit-like ARRAY[i,j]+=v]"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
w = {k: v.copy() for k, v in dict(np.load(ROOT / "base.npz")).items()}
out, S, D, theta, delta, acts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
assert not (t["hidden"][:, D] > 0).any(), "unit D is not dead in the baseline trace"
w["7.weight"][D] = w["7.weight"][S]
w["7.bias"][D] = np.float32(w["7.bias"][S] - theta)
w["9.weight"][:, D] = 0.0
for a in [int(v) for v in acts.split(",")]:
    w["9.weight"][a, D] = np.float32(delta)
for spec in sys.argv[7:]:
    m = re.fullmatch(r"([0-9a-z.]+)\[([0-9,]+)\](\+=|=)(.+)", spec.replace(" ", ""))
    name, idx, op, val = m.groups()
    ix = tuple(int(s) for s in idx.split(","))
    if op == "+=":
        w[name][ix] += np.float32(float(val))
    else:
        w[name][ix] = np.float32(float(val))
for k in w:
    w[k] = w[k].astype(np.float32)
np.savez(ROOT / out, **w)
print("wrote", out, "dead unit", D, "copy of", S, "theta", theta, "delta", delta, "actions", acts)
