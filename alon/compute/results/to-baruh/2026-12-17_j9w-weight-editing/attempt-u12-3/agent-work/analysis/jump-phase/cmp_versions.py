"""Compare two locator outputs: python cmp_versions.py OLD.npz NEW.npz [N] -> prints list EP:POS of disagreements."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
_, _, pos = stack_index(t)
a = np.load(OUT / sys.argv[1])
b = np.load(OUT / sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
d = np.abs(a["y"] - b["y"])
for th in (1, 2, 3, 5, 10):
    print(f"|feet diff| > {th}: {int((d > th).sum())} of {len(d)}")
big = np.flatnonzero(d > 3)
ep = t["episode"]
print("by episode:", {int(e): int(c) for e, c in zip(*np.unique(ep[big], return_counts=True))})
rng = np.random.default_rng(3)
pick = np.sort(rng.choice(big, min(N, len(big)), replace=False)) if len(big) else []
print("list:" + ",".join(f"{ep[i]}:{pos[i]}" for i in pick))
for i in pick:
    print(f"ep {ep[i]} pos {pos[i]} old feet {a['y'][i]:.0f} new feet {b['y'][i]:.0f}")
