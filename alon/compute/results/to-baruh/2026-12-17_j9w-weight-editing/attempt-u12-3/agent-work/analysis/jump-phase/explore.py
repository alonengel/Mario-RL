"""Exploration: basic layout of trace and pictures. Run from packet folder."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

t, res = load_trace(0)
for k, v in t.items():
    print(k, v.shape, v.dtype)
ep = t["episode"]
print("episodes:", np.unique(ep))
pics = t["picture"]
# global value histogram (top values)
v, c = np.unique(pics, return_counts=True)
o = np.argsort(-c)[:25]
print("top pixel values:", list(zip(v[o].tolist(), c[o].tolist())))
# per row profile of the median picture
med = np.median(pics[:2000].astype(np.float32), axis=0)
print("median picture per row (mean over cols):")
print(np.round(med.mean(1)).astype(int).tolist())
# x_before vs step increments
x = t["x_before"].astype(int)
dx = np.diff(x)
same = ep[1:] == ep[:-1]
print("dx per decision percentiles:", np.percentile(dx[same], [0, 1, 5, 25, 50, 75, 95, 99, 100]))
idx, valid, pos = stack_index(t)
print("valid rows", valid.sum())
