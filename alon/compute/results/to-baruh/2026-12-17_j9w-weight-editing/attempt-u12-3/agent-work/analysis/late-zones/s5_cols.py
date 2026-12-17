"""W9 columns (call-001 weights) of selected units, raw and centred (minus the mean over the 12 actions), and
activation summaries in call 001 by x-zone (exact hidden)."""
import sys

import numpy as np

from lz_common import ROOT, SHORT, exact_hidden, load_trace, load_weights

units = [int(u) for u in sys.argv[1].split(",")] if len(sys.argv) > 1 else \
    [349, 367, 322, 432, 379, 463, 137, 244, 335, 148, 446, 93, 26, 189, 159, 122, 447, 153, 89, 15, 429]
w = load_weights(ROOT / "log/calls/001/weights.npz")
W9 = w["9.weight"].astype(np.float64)
print("unit | mean |  " + " ".join(f"{s:>6s}" for s in SHORT) + "   (centred)")
for u in units:
    c = W9[:, u]
    print(f"{u:4d} | {c.mean():+.3f} | " + " ".join(f"{v - c.mean():+6.2f}" for v in c))
print("bias  | " + " ".join(f"{v:+6.2f}" for v in w["9.bias"]))
