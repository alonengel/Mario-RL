"""Find hidden units that are never (or almost never) active in call 0, i.e. free slots for a hand-built detector.
Usage: python work/analysis/stuck/s15_dead.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, base  # noqa: E402

D = load(0)
H = D["H"]
w = base()
W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
mx = H.max(0)
frac = (H > 0).mean(0)
l2 = np.linalg.norm(W7, axis=1)
w9n = np.abs(W9).max(0)
dead = np.flatnonzero(mx == 0)
print(f"units never active in {len(H)} rows: {len(dead)}")
order = np.argsort(mx)
print("20 least active units: unit, max act, frac>0, row L2, bias, max|W9 col|")
for u in order[:20]:
    print(f"  {u:3d} max {mx[u]:.4f} frac {frac[u]:.4f} L2 {l2[u]:.2f} b {b7[u]:+.3f} |W9| {w9n[u]:.3f}")
