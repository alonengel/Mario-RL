"""Exploratory candidate (late area): 'stop holding A when the mid-block group is close' (not recommended, see report).

Dead unit 4 becomes a thresholded copy of trained unit 399 (an 'approaching the brick-?-brick group at x 1232' unit,
active at x 1180-1240 with pre-activation up to 19.4 there and at most 10.6 anywhere else in 16,444 recorded rows):
    7.weight[4,:] = 7.weight[399,:];  7.bias[4] = 7.bias[399] - 12      -> h4 = relu(pre399 - 12)
and it only pushes R+B (run without A):  9.weight[:,4] = 0;  9.weight[3,4] = 0.5
Built on work/try1.npz (step 1). Writes work/analysis/late/cand_mid399rb.npz.
Usage: python work/analysis/late/make_cand_mid399rb.py"""
import numpy as np
from latelib import ROOT, HERE

w = {k: v.copy() for k, v in np.load(ROOT / "work" / "try1.npz").items()}
base = dict(np.load(ROOT / "base.npz"))
# unit 4 must be dead in try1 on every recorded row (checked from the caches)
for call in (0, 1):
    c = np.load(HERE / f"cache_{call:03d}.npz")
    assert (c["h"][:, 4] == 0).all(), "unit 4 is not dead"
w["7.weight"][4, :] = w["7.weight"][399, :]
w["7.bias"][4] = w["7.bias"][399] - np.float32(12.0)
w["9.weight"][:, 4] = 0.0
w["9.weight"][3, 4] = np.float32(0.5)
for k, v in w.items():
    assert v.dtype == np.float32, k
    if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
        assert v.tobytes() == base[k].tobytes(), k
np.savez(HERE / "cand_mid399rb.npz", **w)
t1 = dict(np.load(ROOT / "work" / "try1.npz"))
print({k: int((w[k] != t1[k]).sum()) for k in w if (w[k] != t1[k]).any()})
