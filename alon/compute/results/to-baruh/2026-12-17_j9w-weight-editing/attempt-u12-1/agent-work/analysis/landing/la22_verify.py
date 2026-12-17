"""Explicit value check of the candidate files: the new units' rows / biases / columns are exactly as described in
la16_make.py, every other entry equals work/try3.npz, all arrays are float32 with base.npz shapes, and the protected
arrays are bit-identical to base.npz.
Usage: python work/analysis/landing/la22_verify.py"""
import numpy as np

from lalib import HERE, ROOT, NETS, load_weights, PROTECTED

base = load_weights(ROOT / "base.npz")
t3 = load_weights(NETS["try3"])


def report(name, w, expect_units):
    ok = set(w) == set(base) and all(w[k].dtype == np.float32 and w[k].shape == base[k].shape for k in w)
    prot = all(w[k].tobytes() == base[k].tobytes() for k in PROTECTED)
    W7, b7, W9 = w["7.weight"], w["7.bias"], w["9.weight"]
    other = np.ones(512, bool)
    other[expect_units] = False
    same7 = np.array_equal(W7[other], t3["7.weight"][other]) and np.array_equal(b7[other], t3["7.bias"][other])
    same9 = np.array_equal(W9[:, other], t3["9.weight"][:, other]) and np.array_equal(w["9.bias"], t3["9.bias"])
    print(f"{name}: arrays/dtypes/shapes ok {ok}; protected bit-identical {prot}; all other units equal try3 {same7 and same9}")
    return W7, b7, W9


w = load_weights(HERE / "cand_L139M.npz")
W7, b7, W9 = report("cand_L139M", w, [3])
mask = np.zeros((7, 7), np.float32)
mask[5:7, 1:5] = 1
exp = (t3["7.weight"][139].reshape(64, 7, 7) * mask[None]).reshape(-1)
print(f"  unit 3 row == 139 restricted to rows 5-6 x cols 1-4: {np.array_equal(W7[3], exp)}; nonzero cells "
      f"{sorted(set((int(i % 49) // 7, int(i % 49) % 7) for i in np.flatnonzero(W7[3])))}")
print(f"  bias {b7[3]:.4f} = b139 + 1.0 ({t3['7.bias'][139] + 1.0:.4f}); column {W9[:, 3].tolist()}")

w = load_weights(HERE / "cand_G1R.npz")
W7, b7, W9 = report("cand_G1R", w, [5, 6])
for u, T in ((5, 18.5), (6, 20.5)):
    print(f"  unit {u}: row == row 122 {np.array_equal(W7[u], t3['7.weight'][122])}; bias {b7[u]:.4f} = b122 - {T} "
          f"({t3['7.bias'][122] - np.float32(T):.4f}); column {W9[:, u].tolist()}")
