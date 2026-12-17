"""Turn a dead hidden unit D into a thresholded detector built from live units S1..Sk:
  W7[D] = sum_k W7[Sk], b7[D] = sum_k b7[Sk] - THETA   (pre-activation = sum of their pre-activations - THETA)
  W9[:, D] = 0 except W9[A, D] = DELTA for each listed action A.
python make_combo_unit.py OUT.npz S1,S2,.. D THETA DELTA A1[,A2..] [BASE_NPZ]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
out, srcs, D, theta, delta, acts = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
basefile = sys.argv[7] if len(sys.argv) > 7 else "base.npz"
w = {k: v.copy() for k, v in dict(np.load(ROOT / basefile)).items()}
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
assert not (t["hidden"][:, D] > 0).any(), "unit D is not dead in the baseline trace"
S = [int(s) for s in srcs.split(",")]
w["7.weight"][D] = w["7.weight"][S].astype(np.float64).sum(0).astype(np.float32)
w["7.bias"][D] = np.float32(float(w["7.bias"][S].astype(np.float64).sum()) - theta)
w["9.weight"][:, D] = 0.0
for a in [int(v) for v in acts.split(",")]:
    w["9.weight"][a, D] = np.float32(delta)
for k in w:
    w[k] = w[k].astype(np.float32)
np.savez(ROOT / out, **w)
print(f"wrote {out}: unit {D} = relu(sum z{S} - {theta}), W9[{acts},{D}] = {delta}")
