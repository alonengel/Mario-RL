"""Edit size of the candidates: changed entries and L2 of the change, against work/try3.npz and against base.npz.
Usage: python p29_editsize.py
"""
import numpy as np

from p1lib import HERE, ROOT, load_weights, TRY3

base = load_weights(ROOT / "base.npz")
t3 = load_weights(TRY3)
for name in ("cand_nobrake", "cand_nobrake2"):
    w = load_weights(HERE / f"{name}.npz")
    for ref_name, ref in (("try3", t3), ("base", base)):
        parts = []
        for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
            d = w[k].astype(np.float64) - ref[k]
            n = int((d != 0).sum())
            if n:
                parts.append(f"{k}: {n} entries, L2 {np.sqrt((d * d).sum()):.2f}")
        print(f"{name} vs {ref_name}: " + "; ".join(parts))
