"""List resting runs (>= MINLEN pictures with feet within +-1 of the run median) at elevated levels."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
ep = t["episode"]
x = t["x_before"].astype(int)
f = L["y"].astype(int)
_, _, pos = stack_index(t)
MINLEN = int(sys.argv[1]) if len(sys.argv) > 1 else 4
n = len(f)
k = 0
rows = []
while k < n:
    j = k
    while j + 1 < n and ep[j + 1] == ep[k] and np.abs(f[k:j + 2] - np.median(f[k:j + 2])).max() <= 1:
        j += 1
    if j - k + 1 >= MINLEN:
        Lv = int(round(np.median(f[k:j + 1])))
        if Lv <= 66:
            rows.append((Lv, x[k:j + 1].min(), x[k:j + 1].max(), ep[k], pos[k], j - k + 1))
    k = j + 1
rows.sort()
for r in rows:
    if r[5] < 40:
        print("L %d x %d-%d ep %d pos %d len %d" % r)
print("long runs (>=40) summarized:", [(r[0], r[1], r[2], r[3], r[5]) for r in rows if r[5] >= 40][:20])
