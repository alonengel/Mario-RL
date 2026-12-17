"""Share of a unit's summed activation within x ranges (analysis only)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace  # noqa: E402

t, res = load_trace(0)
h = t["hidden"].astype(np.float32)
x = t["x_before"].astype(int)
ep = t["episode"].astype(int)
for u, rngs in ((382, [(450, 600), (400, 600), (0, 100)]), (17, [(0, 100)]), (159, [(400, 450)]), (122, [(250, 300), (750, 800)])):
    tot = h[:, u].sum()
    print(u, " ".join(f"x[{a},{b}): {h[(x >= a) & (x < b), u].sum() / tot:.2f}" for a, b in rngs))
# where were the non-loop LOW stalls of the games with many 382 rows?
q = t["q"].max(1)
for e in (2, 6, 10, 12, 22, 26):
    s = (ep == e) & (q <= 5)
    xs = x[s]
    vals, cnt = np.unique(xs // 50 * 50, return_counts=True)
    top = np.argsort(-cnt)[:3]
    print(f"ep {e}: LOW rows {s.sum()}, main x bins {[(int(vals[k]), int(cnt[k])) for k in top]}, "
          f"382 active among them {np.mean(h[s, 382] > 0):.2f}")
