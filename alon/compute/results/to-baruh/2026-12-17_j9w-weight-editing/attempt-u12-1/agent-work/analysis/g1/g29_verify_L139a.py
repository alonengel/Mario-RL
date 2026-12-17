"""Explicit check of cand_L139a.npz: unit-10 row/bias/column as specified, everything else identical to try1, protected
arrays identical to base.npz, all float32.
Usage: python work/analysis/g1/g29_verify_L139a.py"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
c = dict(np.load(ROOT / "work" / "analysis" / "g1" / "cand_L139a.npz"))
t = dict(np.load(ROOT / "work" / "try1.npz"))
b = dict(np.load(ROOT / "base.npz"))
assert set(c) == set(t) == set(b)
assert all(v.dtype == np.float32 for v in c.values())
for k in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"):
    assert np.array_equal(c[k], b[k]), k
assert np.array_equal(c["7.weight"][10], t["7.weight"][139])
assert c["7.bias"][10] == t["7.bias"][139] - np.float32(12.0)
col = np.zeros(12, np.float32); col[3] = 2.0
assert np.array_equal(c["9.weight"][:, 10], col)
m7 = np.ones(512, bool); m7[10] = False
assert np.array_equal(c["7.weight"][m7], t["7.weight"][m7]) and np.array_equal(c["7.bias"][m7], t["7.bias"][m7])
assert np.array_equal(np.delete(c["9.weight"], 10, axis=1), np.delete(t["9.weight"], 10, axis=1))
assert np.array_equal(c["9.bias"], t["9.bias"])
print("cand_L139a.npz OK: 7.bias[10] =", c["7.bias"][10], "; 9.weight[:,10] =", c["9.weight"][:, 10])
