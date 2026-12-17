"""Verify a candidate file: float32, all arrays present, protected arrays bit-identical to base.npz, and list every entry
that differs from try1 (with old/new values for 7.bias and 9.weight, and the L2 of the 7.weight change).
Usage: python p31_check_cand.py FILE.npz"""
import sys
import numpy as np
from pzc import ROOT, load_weights

w = load_weights(ROOT / sys.argv[1])
b = load_weights(ROOT / "base.npz")
t = load_weights(ROOT / "work" / "try1.npz")
assert set(w) == set(b)
for k in b:
    assert w[k].dtype == np.float32 and w[k].shape == b[k].shape and np.isfinite(w[k]).all(), k
    if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
        assert w[k].tobytes() == b[k].tobytes(), k
print("format OK; protected arrays bit-identical to base.npz")
for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
    d = np.argwhere(w[k] != t[k])
    if not len(d):
        continue
    if k == "7.weight":
        rows = sorted(set(int(r) for r in d[:, 0]))
        for r in rows:
            print(f"  7.weight row {r}: {int((d[:, 0] == r).sum())} entries changed, L2 of change {np.linalg.norm(w[k][r] - t[k][r]):.3f};"
                  f" equals row 367: {np.array_equal(w[k][r], t[k][367])}")
    else:
        for idx in d:
            idx = tuple(int(v) for v in idx)
            print(f"  {k}{list(idx)}: {t[k][idx]:+.5f} -> {w[k][idx]:+.5f}")
print("try1 7.bias[367] =", float(t["7.bias"][367]))
