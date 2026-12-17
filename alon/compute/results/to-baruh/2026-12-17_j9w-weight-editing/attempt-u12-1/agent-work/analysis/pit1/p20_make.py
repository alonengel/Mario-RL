"""Build the pit-1 candidates on work/try3.npz (step 3). Thresholded copies of a trained unit in the reserved dead
unit 12 (unit 13 left untouched).

cand_nobrake.npz   unit 12 = relu(pre227 - 16)  ->  L, L+A, L+B, L+A+B  -3.0 each (all other actions 0)
cand_nobrake2.npz  unit 12 = relu(pre227 - 16)  ->  L, L+A, L+B, L+A+B  -2.0 each (same as step-3 unit 4's size)

Checks: all arrays float32 and finite, same names/shapes as base.npz, protected arrays (0.*, 2.*, 4.*) bit-identical
to base.npz, and the only differences from try3 are 7.weight row 12, 7.bias[12] and 9.weight[:, 12].
Usage: python p20_make.py
"""
import numpy as np

from p1lib import HERE, ROOT, load_weights, TRY3

CANDS = {
    "nobrake": [(12, 227, 16.0, {6: -3.0, 7: -3.0, 8: -3.0, 9: -3.0})],
    "nobrake2": [(12, 227, 16.0, {6: -2.0, 7: -2.0, 8: -2.0, 9: -2.0})],
}
base = load_weights(ROOT / "base.npz")
t3 = load_weights(TRY3)
for name, units in CANDS.items():
    w = {k: v.copy() for k, v in t3.items()}
    for dst, src, T, pushes in units:
        w["7.weight"][dst, :] = w["7.weight"][src, :]
        w["7.bias"][dst] = w["7.bias"][src] - np.float32(T)
        w["9.weight"][:, dst] = 0.0
        for a, v in pushes.items():
            w["9.weight"][a, dst] = np.float32(v)
    assert set(w) == set(base)
    for k in w:
        assert w[k].dtype == np.float32 and w[k].shape == base[k].shape and np.isfinite(w[k]).all(), k
    prot = all(w[k].tobytes() == base[k].tobytes() for k in base if k.split(".")[0] in ("0", "2", "4"))
    diff = {k: int((w[k] != t3[k]).sum()) for k in w if (w[k] != t3[k]).any()}
    rows7 = np.unique(np.nonzero(w["7.weight"] != t3["7.weight"])[0]).tolist()
    cols9 = np.unique(np.nonzero(w["9.weight"] != t3["9.weight"])[1]).tolist()
    np.savez(HERE / f"cand_{name}.npz", **w)
    vs_base = {k: int((w[k] != base[k]).sum()) for k in w if (w[k] != base[k]).any()}
    print(f"cand_{name}.npz: protected arrays identical to base: {prot}; changed vs try3: {diff} "
          f"(7.weight rows {rows7}, 9.weight columns {cols9}); entries changed vs base: {vs_base}")
