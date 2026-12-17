"""Render frames where selected units are most active outside stuck states, and least active inside stuck states."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from png import tile, write_png
from common import load, NAMES, ROOT

d = load()
H, q, x, ep, step, pic = d["H"], d["q"], d["x"], d["ep"], d["step"], d["t"]["picture"]
mq = q.max(1)
stuck = mq < 5
units = [349, 322, 367, 379, 432, 137, 463]
rows = []
for h in units:
    a = H[:, h]
    ns = np.flatnonzero(~stuck)
    top_ns = ns[np.argsort(-a[ns])][:4]
    st = np.flatnonzero(stuck)
    low_st = st[np.argsort(a[st])][:2]
    sel = list(top_ns) + list(low_st)
    print(f"unit {h}: top non-stuck " + ", ".join(f"ep{ep[i]} s{step[i]} x{x[i]} a{a[i]:.1f} Q{mq[i]:.0f}" for i in top_ns)
          + " | lowest stuck " + ", ".join(f"ep{ep[i]} s{step[i]} x{x[i]} a{a[i]:.1f} Q{mq[i]:.0f}" for i in low_st))
    rows.extend(pic[i] for i in sel)
out = ROOT / "work" / "img" / "stuck-units_unitpics.png"
write_png(out, tile(rows, 6), scale=2)
print("wrote", out, "(rows = units", units, "; cols 1-4 top non-stuck, cols 5-6 lowest stuck)")
