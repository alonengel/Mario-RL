"""Builds the optional candidate of the critic2 area on top of step 3 (work/try3.npz).

cand_e4t28.npz: E4 threshold 31 -> 28, i.e. 7.bias[4] = 7.bias[230] - 28 (unit 4 = relu(pre230 - 28)); its 9.weight column
(Left actions -2.0 per unit) and its 7.weight row (= 7.weight[230]) are unchanged.
Why 28: a Left veto can only change rows whose greedy action is a Left action. The largest pre230 on any greedy-Left row
before pipe 3 (x < 736) in calls 0-4 is 26.12 (start screen; pipe-2 apex brakes <= 25.99); under 3 HUD swaps and 6
camera shifts (+-1/3 .. +-1 column) of all 411 such observations the maximum is 28.26 and the veto at 28 removes none
(k27_probe_pre230.py). Threshold 28 keeps a margin of 1.9 over the recorded maximum.
Checks: float32, all arrays, protected arrays bit-identical to base.npz, entries changed vs try3.
Usage: python work/analysis/critic2/k29_make.py"""
import numpy as np

from k00_lib import HERE, ROOT, load_weights, check_protected

w = load_weights(ROOT / "work" / "try3.npz")
t3 = load_weights(ROOT / "work" / "try3.npz")
b = load_weights(ROOT / "base.npz")
assert np.array_equal(w["7.weight"][4], w["7.weight"][230])
assert abs(float(w["7.bias"][4]) - (float(w["7.bias"][230]) - 31.0)) < 1e-4
w["7.bias"][4] = w["7.bias"][230] - np.float32(28.0)
assert all(v.dtype == np.float32 for v in w.values()) and set(w) == set(b)
assert all(np.isfinite(v).all() for v in w.values())
assert check_protected(w, b)
np.savez(HERE / "cand_e4t28.npz", **w)
print("cand_e4t28.npz written; entries changed vs try3:",
      {k: int((w[k] != t3[k]).sum()) for k in w if (w[k] != t3[k]).any()},
      "; 7.bias[4]", float(t3["7.bias"][4]), "->", float(w["7.bias"][4]))
