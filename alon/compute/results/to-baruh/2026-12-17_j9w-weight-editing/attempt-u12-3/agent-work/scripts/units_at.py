"""Show selected unit activations (exact hidden) at given (episode, x) rows of call 000.
python units_at.py EP:X [EP:X ...] [--units 349,367,...]"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace

args = [a for a in sys.argv[1:] if not a.startswith("--")]
units = [349, 367, 322, 432, 379, 463, 137, 122]
if "--units" in sys.argv:
    units = [int(u) for u in sys.argv[sys.argv.index("--units") + 1].split(",")]
    args = [a for a in args if a != sys.argv[sys.argv.index("--units") + 1]]
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
rows, h = z["rows"], z["h"]
t, _ = load_trace(0)
pos_of = {r: j for j, r in enumerate(rows)}
print("ep    x  act     Qmax  " + " ".join(f"u{u:>4d}" for u in units))
for a in args:
    e, xx = map(int, a.split(":"))
    cand = [r for r in np.flatnonzero((t["episode"] == e) & (np.abs(t["x_before"] - xx) <= 0)) if r in pos_of]
    for r in cand:
        j = pos_of[r]
        print(f"{e:2d} {xx:4d}  {NAMES[t['action'][r]]:6s} {t['q'][r].max():6.1f}  " + " ".join(f"{h[j, u]:5.1f}" for u in units))
