"""Edit size of a weight file vs base.npz: number of changed entries, L1, L2 and max |change| per array."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
base = dict(np.load(ROOT / "base.npz"))
ed = dict(np.load(ROOT / sys.argv[1]))
tot2 = 0.0
for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
    d = ed[k].astype(np.float64) - base[k].astype(np.float64)
    tot2 += (d ** 2).sum()
    print(f"{k:9s}: changed {int((d != 0).sum()):5d}  L1 {np.abs(d).sum():9.3f}  L2 {np.sqrt((d ** 2).sum()):8.3f}  max {np.abs(d).max():7.3f}")
print(f"total L2 {np.sqrt(tot2):.3f}")
for k in base:
    if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
        assert np.array_equal(base[k], ed[k]), k
    assert ed[k].dtype == np.float32, k
print("protected arrays unchanged, all float32")
