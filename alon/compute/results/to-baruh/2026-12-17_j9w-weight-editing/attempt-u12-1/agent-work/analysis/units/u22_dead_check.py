"""Dead units: are any of them close to firing in the regions few episodes reached (x > 1000)? And how do the
recorded 'hidden' values of dead units look (exactly 0?). Usage: python work/analysis/units/u22_dead_check.py"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call  # noqa: E402

res, tr = load_call(0)
C = np.load(HERE / "cache_000.npz")
G = np.load(HERE / "unit_groups.npz")
rows, pre = C["rows"], C["pre"]
dead = np.setdiff1d(np.arange(512), G["trained"])
xb = tr["x_before"][rows]
print("recorded hidden of dead units: max", float(np.abs(tr["hidden"][:, dead].astype(np.float32)).max()))
for lo, hi in ((0, 600), (600, 1000), (1000, 1400), (1400, 4000)):
    m = (xb >= lo) & (xb < hi)
    if m.sum() == 0:
        continue
    mx = pre[m][:, dead].max(0)
    print(f"x {lo}-{hi}: {m.sum()} rows; dead units' max pre-activation: median {np.median(mx):+.2f}, max {mx.max():+.2f} "
          f"(unit {dead[np.argmax(mx)]}); units with max > -0.5: {int((mx > -0.5).sum())}")
mid = G["mid"]
print("the 11 'mid' units (row L2 0.8-1.2):", mid.tolist(), "max pre", np.round(pre[:, mid].max(0), 2).tolist())
