"""Basic statistics for the assigned units (analysis only, no game play)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace, load_weights, stack_index  # noqa: E402

UNITS = [148, 432, 137, 244, 486, 267, 280, 102, 234, 248, 162, 447, 307, 273, 258, 181, 448, 70, 382, 399, 17, 122, 159]

t, res = load_trace(0)
w = load_weights(ROOT / "base.npz")
h = t["hidden"].astype(np.float32)
q = t["q"].astype(np.float32)
qmax = q.max(1)
ep = t["episode"]
x = t["x_before"].astype(int)
act = t["action"]
n = len(ep)
low, high = qmax <= 5, qmax > 50
print("rows", n, "low", low.sum(), "high", high.sum(), "mid", n - low.sum() - high.sum())
ends = {r["episode"]: r["end"] for r in res["episodes"]}
tl = np.array([ends[e] == "time_limit" for e in ep])
print("time-limit episodes:", sorted({e for e in ends if ends[e] == "time_limit"}), "rows in them", tl.sum())
print("low rows in TL episodes", (low & tl).sum(), "low rows elsewhere", (low & ~tl).sum())
W9 = w["9.weight"]
b7 = w["7.bias"]
W7 = w["7.weight"]
print()
print("unit  f_all  f_low f_high  meanAct maxAct  b7      | centered W9")
for u in UNITS:
    a = h[:, u] > 0
    col = W9[:, u] - W9[:, u].mean()
    print(f"{u:4d} {a.mean():6.3f} {a[low].mean():6.3f} {a[high].mean():6.3f} {h[a, u].mean() if a.any() else 0:7.2f} {h[:, u].max():6.2f} {b7[u]:7.3f} | "
          + " ".join(f"{NAMES[k]}:{col[k]:+.2f}" for k in np.argsort(-col)))
