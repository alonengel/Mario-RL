"""Statistics only. Spatial contribution map of a unit: for selected rows, sum over the 64 conv channels of
feature * 7.weight[u] for each of the 7x7 grid cells (cell (r,c) sees picture rows 8r..8r+35, cols 8c..8c+35), plus the
bias. Shows where in the picture the unit's evidence comes from, and how a strong and a weak case differ.
Usage: python work/analysis/g1/g24_map139.py UNIT c:e:s [c:e:s ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, try1  # noqa: E402

u = int(sys.argv[1])
w = try1()
W = w["7.weight"][u].astype(np.float64).reshape(64, 7, 7)
dd = {}
np.set_printoptions(precision=1, suppress=True, linewidth=160)
for spec in sys.argv[2:]:
    c, e, s = (int(v) for v in spec.split(":"))
    if c not in dd:
        dd[c] = (load_call_data(c), np.load(HERE / f"feat_{c:03d}.npy", mmap_mode="r"))
    d, F = dd[c]
    k = np.flatnonzero((d["episode"] == e) & (d["step"] == s))[0]
    f = np.asarray(F[k], dtype=np.float64).reshape(64, 7, 7)
    m = (f * W).sum(0)
    print(f"c{c} ep {e} s {s} x {d['x_before'][k]} feet {d['mario_row_bottom'][k]}: pre{u} {d['pre'][k, u]:.2f} (sum {m.sum() + w['7.bias'][u]:.2f})")
    print(m)
    top = np.argsort(-((f * W).reshape(64, -1).sum(1)))[:5]
    print("   top channels:", [(int(ch), round(float((f[ch] * W[ch]).sum()), 2)) for ch in top])
