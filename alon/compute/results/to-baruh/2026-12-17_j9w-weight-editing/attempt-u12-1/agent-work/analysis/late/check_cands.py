"""Check candidate files: same arrays as base.npz, float32, finite, protected arrays bit-identical; list the entries that
differ from work/try1.npz. Usage: python work/analysis/late/check_cands.py FILE.npz [FILE.npz ...]"""
import sys
import numpy as np
from latelib import ROOT

base = dict(np.load(ROOT / "base.npz"))
t1 = dict(np.load(ROOT / "work" / "try1.npz"))
EDITABLE = {"7.weight", "7.bias", "9.weight", "9.bias"}
for f in sys.argv[1:]:
    w = dict(np.load(ROOT / f))
    assert set(w) == set(base), f
    for k in base:
        assert w[k].dtype == np.float32 and w[k].shape == base[k].shape, (f, k)
        assert np.isfinite(w[k]).all(), (f, k)
        if k not in EDITABLE:
            assert w[k].tobytes() == base[k].tobytes(), (f, k)
    diff = {k: int((w[k] != t1[k]).sum()) for k in w if (w[k] != t1[k]).any()}
    print(f"{f}: OK (float32, finite, protected arrays identical); entries changed vs try1: {diff}")
