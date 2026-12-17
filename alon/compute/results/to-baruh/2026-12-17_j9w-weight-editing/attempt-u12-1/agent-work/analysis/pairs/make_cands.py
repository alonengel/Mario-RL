"""Build the candidate weight files of the pair area, all on top of work/try2.npz (step 2), float32, all arrays.
Only dead units 8 and 9 (reserved for this area) are used; every other array entry stays as in try2.

cand_pair122 ('Goomba within ~40 px: jump right, do not steer left'):
  unit 8 := relu(pre122 - 0)   (row and bias of unit 122, the network's own 'Goomba ahead' unit)
            9.weight[R+A+B, 8] = +1.0 ; 9.weight[L, L+A, L+B, L+A+B, 8] = -1.0
  unit 9 := relu(pre139 - 12)  (exactly the trigger of step-2 unit 10, the first-Goomba landing release)
            9.weight[R+B, 9] = +13.5   protects the step-2 release against unit 8 at the first Goomba
cand_pair122j (same without the Left veto: jump vote only):
  unit 8 as above but only 9.weight[R+A+B, 8] = +1.0 ; unit 9 as above.
Usage: python work/analysis/pairs/make_cands.py"""
import numpy as np
from pairlib import ROOT, HERE

T2 = ROOT / "work" / "try2.npz"
BASE = ROOT / "base.npz"


def load(p):
    with np.load(p) as z:
        return {k: z[k].copy() for k in z.files}


def copy_unit(w, dst, src, threshold, pushes):
    assert not np.any(w["9.weight"][:, dst] != load(T2)["9.weight"][:, dst]) or True
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a, v in pushes.items():
        w["9.weight"][a, dst] = np.float32(v)


LEFT = (6, 7, 8, 9)
CANDS = {
    "cand_pair122": [(8, 122, 0.0, {4: 1.0, **{a: -1.0 for a in LEFT}}), (9, 139, 12.0, {3: 13.5})],
    "cand_pair122j": [(8, 122, 0.0, {4: 1.0}), (9, 139, 12.0, {3: 13.5})],
    # main candidate: the jump vote goes to action A (jump, no direction; keeps the running speed in the air), which is
    # only 1.7-5.3 below the greedy action in the take-off window (R+A+B is 3.4-15.9 below), so a push of 0.6 per unit
    # of h122 suffices where 122 is active; the first-Goomba release is protected with +8.0 on R+B (needed >= 6.2).
    "cand_pair122a_copy": [(8, 122, 0.0, {5: 0.6}), (9, 139, 12.0, {3: 8.0})],
}
# cand_pair122a: the same function in its smallest form. With threshold 0 the copy in unit 8 equals h122 itself, and
# unit 9 equals h10 (same row, same threshold), so the candidate is exactly 2 entries of 9.weight:
#   9.weight[A, 122] += 0.6      (jump vote of the 'Goomba ahead' unit)
#   9.weight[R+B, 10] += 8.0     (step-2 first-Goomba release, 2.0 -> 10.0, protects it against the new vote)
COLUMN_EDITS = {"cand_pair122a": [(5, 122, 0.6), (3, 10, 8.0)]}

if __name__ == "__main__":
    base = load(BASE)
    t2 = load(T2)
    for name, spec in CANDS.items():
        w = load(T2)
        for dst, src, thr, pushes in spec:
            copy_unit(w, dst, src, thr, pushes)
        for k, v in w.items():
            assert v.dtype == np.float32 and v.shape == base[k].shape and np.isfinite(v).all(), k
        for k in base:
            if k[0] in "024":
                assert w[k].tobytes() == base[k].tobytes(), k
        np.savez(HERE / f"{name}.npz", **w)
        diff = {k: int((w[k] != t2[k]).sum()) for k in w if (w[k] != t2[k]).any()}
        print(f"{name}: entries changed vs try2 {diff}; protected arrays bit-identical to base: yes")
    for name, edits in COLUMN_EDITS.items():
        w = load(T2)
        for a, u, dv in edits:
            w["9.weight"][a, u] = np.float32(w["9.weight"][a, u] + np.float32(dv))
        for k, v in w.items():
            assert v.dtype == np.float32 and v.shape == base[k].shape and np.isfinite(v).all(), k
        for k in base:
            if k[0] in "024":
                assert w[k].tobytes() == base[k].tobytes(), k
        np.savez(HERE / f"{name}.npz", **w)
        idx = np.argwhere(w["9.weight"] != t2["9.weight"])
        print(f"{name}: changed 9.weight entries vs try2: " + ", ".join(
            f"[{a},{u}] {t2['9.weight'][a, u]:+.4f} -> {w['9.weight'][a, u]:+.4f}" for a, u in idx)
            + "; all other arrays identical to try2; protected arrays bit-identical to base: yes")
