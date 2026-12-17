"""Independent file check of the candidates (same rules as the tool's check_edit, re-implemented here):
same array names as base.npz, float32, same shapes, finite, protected arrays (not 7.*/9.*) bit-identical to base;
and the entries that differ from work/try2.npz.
Usage: python work/analysis/pairs/check_cands.py"""
import numpy as np
from pairlib import ROOT, HERE

EDITABLE = {"7.weight", "7.bias", "9.weight", "9.bias"}


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


base = load(ROOT / "base.npz")
t2 = load(ROOT / "work" / "try2.npz")
for f in sorted(HERE.glob("cand_*.npz")):
    w = load(f)
    ok = set(w) == set(base)
    for k, b in base.items():
        ok &= w[k].dtype == np.float32 and w[k].shape == b.shape and bool(np.isfinite(w[k]).all())
        if k not in EDITABLE:
            ok &= w[k].tobytes() == b.tobytes()
    d = {k: int((w[k] != t2[k]).sum()) for k in w if (w[k] != t2[k]).any()}
    l2 = {k: float(np.sqrt(((w[k].astype(np.float64) - t2[k]) ** 2).sum())) for k in d}
    print(f"{f.name}: valid {ok}; changed vs try2 {d}; L2 vs try2 " + ", ".join(f"{k} {v:.2f}" for k, v in l2.items()))
