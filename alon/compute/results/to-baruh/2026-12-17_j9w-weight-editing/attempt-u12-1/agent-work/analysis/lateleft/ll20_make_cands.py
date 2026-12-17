"""Build the late-left candidates on top of step 2 (work/try2.npz). Files are written to this folder.

cand_ll_strict.npz  ("no left in the late level", strictly silent before pipe 4)
  EDGE+  existing step-2 unit 2 = relu(pre37 - 16.5): its veto on L, L+A, L+B, L+A+B goes from -1.0 to -3.0
  BLK    dead unit 3 := relu(pre170 - 47.0), new 9.weight column: L, L+A, L+B, L+A+B -1.5
cand_ll_tall.npz    ("no left braking in the descent behind a tall pipe": pipes 3 and 4; NOT silent before pipe 4)
  TALL   dead unit 4 := relu(pre230 - 31.0), new 9.weight column: L, L+A, L+B, L+A+B -2.0

Checks: dead units 3 and 4 have pre-activation < 0 on every recorded row (calls 0-3); every array float32 and
finite; protected arrays (0.*, 2.*, 4.*) bit-identical to base.npz; lists every entry that differs from try2.
Usage: python work/analysis/lateleft/ll20_make_cands.py"""
import numpy as np
from lllib import HERE, ROOT, load

LEFT = [6, 7, 8, 9]
t2 = {k: v.copy() for k, v in np.load(ROOT / "work" / "try2.npz").items()}
base = dict(np.load(ROOT / "base.npz"))

# dead-unit check on all recorded rows
for call in (0, 1, 2, 3):
    pre = load(call)["pre"]
    for u in (3, 4, 5):
        assert pre[:, u].max() < 0, (call, u, pre[:, u].max())
print("units 3, 4, 5: pre-activation < 0 on every recorded row of calls 0-3 (dead)")


def copy_unit(w, dst, src, threshold, push):
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a in LEFT:
        w["9.weight"][a, dst] = np.float32(push)


def check_and_save(w, name):
    for k, v in w.items():
        assert v.dtype == np.float32 and v.shape == base[k].shape and np.isfinite(v).all(), k
    for k in base:
        if k[0] in "024":
            assert w[k].tobytes() == base[k].tobytes(), k
    np.savez(HERE / name, **w)
    diff = {k: int((w[k] != t2[k]).sum()) for k in w if (w[k] != t2[k]).any()}
    dbase = {k: int((w[k] != base[k]).sum()) for k in w if (w[k] != base[k]).any()}
    print(f"{name}: entries changed vs try2 {diff}; vs base {dbase}; protected arrays bit-identical to base")


# strict
w = {k: v.copy() for k, v in t2.items()}
assert np.allclose(w["9.weight"][LEFT, 2], -1.0)
for a in LEFT:
    w["9.weight"][a, 2] = np.float32(-3.0)
copy_unit(w, 3, 170, 47.0, -1.5)
check_and_save(w, "cand_ll_strict.npz")

# tall
w = {k: v.copy() for k, v in t2.items()}
copy_unit(w, 4, 230, 31.0, -2.0)
check_and_save(w, "cand_ll_tall.npz")
