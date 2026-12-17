"""Edit size of each candidate file against base.npz (as mario_tool measures it) and against try1.npz:
number of changed entries and L2 of the change per editable array. Usage: python edit_size.py"""
import numpy as np
from pitlib import load_weights, ROOT, TRY1, HERE

base = load_weights(ROOT / "base.npz")
t1 = load_weights(TRY1)
for fn in ("cand_p2out.npz", "cand_edge.npz", "cand_p2both.npz", "cand_p2both_strong.npz"):
    w = load_weights(HERE / fn)
    for ref_name, ref in (("base", base), ("try1", t1)):
        parts = []
        for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
            d = w[k].astype(np.float64) - ref[k]
            n = int((d != 0).sum())
            if n:
                parts.append(f"{k}: {n} entries, L2 {np.sqrt((d * d).sum()):.2f}")
        print(f"{fn} vs {ref_name}: " + "; ".join(parts))
