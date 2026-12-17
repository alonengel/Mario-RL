"""Where does m = x - cumulative scroll change its steady value? python drift_check.py EP"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, res = load_trace(0)
z = np.load(OUT / "scroll.npz")
inc = z["inc"].copy()
cost = z["cost"]
e = int(sys.argv[1])
ep = t["episode"]
x = t["x_before"].astype(int)
inc[inc < 0] = 0
rr = np.flatnonzero(ep == e)
C = np.cumsum(inc[rr])
m = x[rr] - C
line = []
for k, i in enumerate(rr):
    srt = np.sort(cost[i]) if k else [0, 0]
    line.append(f"{k}:x{x[i]}:i{inc[i]}:m{m[k]}" + ("?" if k and srt[1] - srt[0] < 0.3 else ""))
for k in range(0, len(line), 10):
    print("  ".join(line[k:k + 10]))
