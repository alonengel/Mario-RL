"""Per-unit summary of the active hidden units. python units.py CALL [WEIGHTS]"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights

call = int(sys.argv[1])
w = load_weights(sys.argv[2] if len(sys.argv) > 2 else ROOT / "base.npz")
t, res = load_trace(call)
h = t["hidden"].astype(np.float32)
W9 = w["9.weight"]
q = t["q"]
qmax = q.max(1)
low, high = qmax <= 5, qmax > 50
act = h > 0
alive = np.flatnonzero(act.any(0))
m = W9.mean(0)
print(f"{len(alive)} units ever active. Columns: freq(all) freq(low) freq(high) meanact|active  value-weight m_h; "
      "centered W9 column (only differences matter)")
print("unit  f_all  f_low f_high  mean  max    m_h  | " + " ".join(f"{n:>6s}" for n in NAMES))
rows = []
for u in alive:
    col = W9[:, u] - W9[:, u].mean()
    rows.append((u, act[:, u].mean(), act[low, u].mean(), act[high, u].mean(), h[act[:, u], u].mean(), h[:, u].max(), m[u], col))
rows.sort(key=lambda r: -r[1])
for u, fa, fl, fh, ma, mx, mu, col in rows:
    print(f"{u:4d} {fa:6.3f} {fl:6.3f} {fh:6.3f} {ma:5.2f} {mx:5.2f} {mu:6.3f} | " + " ".join(f"{c:6.2f}" for c in col))
np.save(ROOT / "work" / "alive_units.npy", alive)
