"""Exploration of the data available for a landing detector (call 000). Offline statistics only."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace, stack_index  # noqa: E402

t, res = load_trace(0)
print("trace keys", {k: (v.shape, v.dtype) for k, v in t.items()})
lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
print("labels keys", {k: (lab[k].shape, lab[k].dtype) for k in lab.files})
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
print("loc keys", {k: (loc[k].shape, loc[k].dtype) for k in loc.files})
z = np.load(ROOT / "work/cache/feat_000.npz")
print("feat keys", {k: (z[k].shape, z[k].dtype) for k in z.files})
he = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
print("hidden_exact", {k: (he[k].shape, he[k].dtype) for k in he.files})
print("rows equal:", np.array_equal(he["rows"], z["rows"]))
alive = np.load(ROOT / "work/alive_units.npy")
print("alive", alive.shape, alive[:10])
idx, valid, pos = stack_index(t)
ph = lab["phase"]
land = lab["land"]
ep = t["episode"]
m = loc["m"]
f = loc["y"]
print("m percentiles", np.percentile(m, [0, 5, 25, 50, 75, 95, 100]))
rows = z["rows"]
print("phase counts rebuilt", np.bincount(ph[rows], minlength=5), "land", land[rows].sum())
# first ground after down
prv_same = np.r_[False, ep[1:] == ep[:-1]]
fg = np.zeros(len(ph), bool)
fg[1:] = (ph[1:] == 0) & (ph[:-1] == 2) & prv_same[1:]
print("first-ground-after-DOWN rows (all):", fg.sum(), " rebuilt:", fg[rows].sum())
# landing level: feet row of the first ground picture
lv = f[np.flatnonzero(fg)]
print("landing feet rows (first ground pictures) histogram:", np.unique(lv, return_counts=True))
mm = m[np.flatnonzero(fg)]
print("m at first-ground rows percentiles", np.percentile(mm, [0, 5, 25, 50, 75, 95, 100]))
print("frac m==0 at fg", (mm == 0).mean())
print("x_before at fg pct", np.percentile(t["x_before"][fg], [0, 25, 50, 75, 100]))
