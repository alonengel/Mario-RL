"""Print W9 columns (per action) for given hidden units, relative to their mean over actions."""
import sys

import numpy as np

from common import load, SHORT

d = load()
w = d["w"]
W9, b9, W7, b7 = w["9.weight"], w["9.bias"], w["7.weight"], w["7.bias"]
H = d["H"]
units = [int(u) for u in sys.argv[1].split(",")]
print("b9: " + " ".join(f"{SHORT[a]}={b9[a]:.3f}" for a in range(12)))
print("unit  b7     |W7|   actfrac  meanact |" + " ".join(f"{s:>6s}" for s in SHORT) + "  | mean")
for h in units:
    col = W9[:, h]
    print(f"{h:4d} {b7[h]:6.3f} {np.linalg.norm(W7[h]):6.3f} {(H[:, h] > 0).mean():6.3f} {H[:, h].mean():7.2f} |" +
          " ".join(f"{col[a] - col.mean():6.3f}" for a in range(12)) + f"  | {col.mean():.3f}")
