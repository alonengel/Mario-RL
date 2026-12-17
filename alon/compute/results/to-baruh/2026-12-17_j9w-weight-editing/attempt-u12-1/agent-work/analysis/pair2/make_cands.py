"""Candidate weight files of the pair2 area, all built on work/try4.npz (step 4). Reserved dead units: 3, 8, 9.

cand_e122floor.npz  ("E122 floor"): reshapes step 3's unit-122 -> A vote near its threshold. p = pre122.
    unit 8 = relu(p + 4)  (copy of 122, threshold -4)  -> A +0.6
    unit 9 = relu(p - 4)  (copy of 122, threshold +4)  -> A +0.6
    9.weight[5, 122] -= 1.2                            (122's own A weight: base + 0.6 -> base - 0.6)
  The A vote relative to base becomes V(p) = 0.6*relu(p+4) - 0.6*relu(p) + 0.6*relu(p-4):
    0 for p <= -4; 0.6*(p + 4) for -4..0; 2.4 for 0..4; 0.6*p for p >= 4 (exactly step 3's vote).
  So the vote is unchanged wherever 122 is clearly active (p >= 4: first Goomba, most gap-3-4 descents) and starts
  4 units of pre-activation earlier with a floor of 2.4 near the threshold.

Every file: all arrays float32 and finite, protected arrays (0.*, 2.*, 4.*) bit-identical to base.npz, the reserved
units dead in try4 before the edit. Prints the changed entries vs try4.
Usage: python work/analysis/pair2/make_cands.py"""
import numpy as np

from q00_lib import HERE, ROOT, load_weights, PROTECTED

t4 = load_weights(ROOT / "work" / "try4.npz")
base = load_weights(ROOT / "base.npz")


def copy_unit(w, dst, src, threshold, pushes):
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a, v in pushes.items():
        w["9.weight"][a, dst] = np.float32(v)


def check_and_save(w, name):
    for k, v in w.items():
        assert v.dtype == np.float32 and v.shape == base[k].shape, k
        assert np.isfinite(v).all(), k
    for k in PROTECTED:
        assert w[k].tobytes() == base[k].tobytes(), k
    np.savez(HERE / f"{name}.npz", **w)
    print(f"{name}.npz written")
    for k in t4:
        idx = np.flatnonzero(w[k].ravel() != t4[k].ravel())
        if idx.size:
            d = w[k].ravel()[idx].astype(np.float64) - t4[k].ravel()[idx]
            print(f"   {k}: {idx.size} entries changed vs try4 (L2 {np.sqrt((d * d).sum()):.3f})")


for u in (3, 8, 9):
    assert np.array_equal(t4["9.weight"][:, u], base["9.weight"][:, u]), f"reserved unit {u} was edited before"

# --- E122 floor
w = {k: v.copy() for k, v in t4.items()}
copy_unit(w, 8, 122, -4.0, {5: 0.6})
copy_unit(w, 9, 122, 4.0, {5: 0.6})
w["9.weight"][5, 122] = t4["9.weight"][5, 122] - np.float32(1.2)
print(f"9.weight[5,122]: base {base['9.weight'][5, 122]:.4f}, try4 {t4['9.weight'][5, 122]:.4f}, "
      f"new {w['9.weight'][5, 122]:.4f}")
check_and_save(w, "cand_e122floor")

# --- Left veto at the pair approach from the scenery unit 421 (the lead's option 1, documented)
#   unit 3 = relu(pre421 - 4) -> L, LA, LB, LAB -2.0. pre421 is <= -7.7 on every pipe-2 apex row (braking that must stay)
#   and 4.3..22.5 (median 12.7) on the 25 try4-greedy Left rows of the pair approach (out_q11_left.txt).
w = {k: v.copy() for k, v in t4.items()}
copy_unit(w, 3, 421, 4.0, {6: -2.0, 7: -2.0, 8: -2.0, 9: -2.0})
check_and_save(w, "cand_lv421")
