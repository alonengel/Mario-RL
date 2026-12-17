"""Edit sizes vs base: number of changed entries and L2 per array. python editsize.py EDIT.npz [...]"""
import sys

import numpy as np

from common import ROOT

base = dict(np.load(ROOT / "base.npz"))
for p in sys.argv[1:]:
    e = dict(np.load(p))
    out = []
    for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
        d = e[k].astype(np.float64) - base[k]
        n = int((d != 0).sum())
        if n:
            out.append(f"{k}: {n} changed, L2 {np.sqrt((d * d).sum()):.3f}")
        assert e[k].dtype == np.float32
    others = [k for k in base if k not in ("7.weight", "7.bias", "9.weight", "9.bias") and not np.array_equal(base[k], e[k])]
    print(p.split("/")[-1], "|", "; ".join(out), "| protected arrays changed:", others)
