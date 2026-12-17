"""Size of an edit relative to the current network s2 (and to base.npz)."""
import sys

import numpy as np

from common import net

e = net(sys.argv[1])
for refname in ("s2", "base"):
    r = net(refname)
    print(f"vs {refname}:")
    for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
        d = e[k].astype(np.float64) - r[k]
        n = int((d != 0).sum())
        if n:
            print(f"   {k}: {n} changed, L2 {np.sqrt((d * d).sum()):.3f}, max|d| {np.abs(d).max():.3f}")
