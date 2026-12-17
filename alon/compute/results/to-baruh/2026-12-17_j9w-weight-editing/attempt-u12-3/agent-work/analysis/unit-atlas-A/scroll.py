"""Do the units respond to screen scrolling? Proxy: change of the ground rows (picture rows 76-83) between the newest
picture and the one 1 or 3 decisions earlier (same episode). Analysis only."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace, stack_index  # noqa: E402

UNITS = [148, 432, 137, 244, 486, 267, 280, 102, 234, 248, 162, 447, 307, 273, 258, 181, 448, 70, 382, 399, 17, 122, 159]
t, res = load_trace(0)
h = t["hidden"].astype(np.float32)
q = t["q"].astype(np.float32)
qmax = q.max(1)
idx, valid, pos = stack_index(t)
pics = t["picture"].astype(np.int16)
rows = np.flatnonzero(valid)
g = slice(76, 84)
d3 = np.abs(pics[idx[rows, 3], g] - pics[idx[rows, 0], g]).mean((1, 2))  # newest vs oldest of the stack
static = d3 < 0.5
low, high = qmax[rows] <= 5, qmax[rows] > 50
print(f"rows {len(rows)}; static-ground (no scroll over the 4-frame stack) fraction: all {static.mean():.2f}, LOW {static[low].mean():.2f}, "
      f"HIGH {static[high].mean():.2f}")
print("d3 percentiles LOW:", np.percentile(d3[low], [10, 50, 90]).round(2), " HIGH:", np.percentile(d3[high], [10, 50, 90]).round(2))
mid = ~low & ~high
print(f"MID rows {mid.sum()}: static {static[mid].mean():.2f}")
print("\nunit | mean act: static / scrolling (all rows) | within HIGH: static / scrolling (n static %d) | within LOW: static / scrolling (n scrolling %d)"
      % ((static & high).sum(), (~static & low).sum()))
for u in UNITS:
    hu = h[rows, u]
    def m(s):
        return hu[s].mean() if s.any() else float("nan")
    print(f"{u:4d} | {m(static):6.2f} / {m(~static):6.2f} | {m(static & high):6.2f} / {m(~static & high):6.2f} | "
          f"{m(static & low):6.2f} / {m(~static & low):6.2f}")
