"""Verify candidate files (float32, same arrays as base.npz, protected arrays bit-identical to base.npz, finite) and print
the edit size against base.npz and against try2 (changed entries and L2 per array, as mario_tool measures it).
Usage: python work/analysis/gap23/g23_check.py FILE.npz [FILE.npz ...]"""
import sys
import numpy as np
from g23lib import ROOT, base, load_weights, W_TRY2

b = base()
t2 = W_TRY2()
for f in sys.argv[1:]:
    w = load_weights(ROOT / f)
    assert set(w) == set(b), "array names differ"
    for k in b:
        assert w[k].dtype == np.float32 and w[k].shape == b[k].shape, k
        assert np.isfinite(w[k]).all(), k
        if k.split(".")[0] in ("0", "2", "4"):
            assert w[k].tobytes() == b[k].tobytes(), k
    print(f"{f}: OK (float32, all arrays, protected arrays identical to base.npz)")
    for name, ref in (("base", b), ("try2", t2)):
        parts = []
        for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
            d = w[k].astype(np.float64) - ref[k]
            n = int((d != 0).sum())
            if n:
                parts.append(f"{k}: {n} entries, L2 {np.sqrt((d * d).sum()):.3f}")
        print(f"   vs {name}: " + "; ".join(parts))
