"""Build the critic's candidate files on top of the step-2 network work/try2.npz (float32, all arrays; protected arrays
bit-identical to base.npz).

cand_T4g8.npz     Gate for unit 10's pipe-zone misfire. Reserved dead unit 14 := relu(pre367 - 8) (thresholded copy of the
                  'blocked by a tall pipe' unit 367), 9.weight column: R+B -4.0, all other actions 0.
                  Why: under camera offsets of 6-9 screen px at the pipe-4 base / walk-back, unit 139 reaches 12.5-20.3
                  and unit 10 forces R+B (65 camscan rows). In all 65 rows pre367 >= 10.82, and the veto needed per unit of
                  relu(pre367 - 8) is at most 3.25 (q90 2.48), so -4.0 covers them (x1.2). pre367 is <= -3.27 in every
                  recorded first-Goomba row, so the gate is exactly 0 where unit 10 is meant to act. On the recorded rows
                  of calls 0-3 it changes no decision.
cand_T4t11g8.npz  unit 10 threshold 11 instead of 12 (7.bias[10] = 7.bias[139] - 11): +1.0 of margin at the recorded
                  first-Goomba targets (loss headroom 0.38 / 0.49 -> 1.38 / 1.49); no extra recorded flip. Same gate unit
                  14 = relu(pre367 - 8), but the veto is sized for threshold 11: the camscan misfires at x 840-950 then
                  need up to 3.67 per unit (c19_gate_unit.py 11), so R+B -4.5 (x1.2); 0 recorded changes.
cand_noT4.npz     control: unit 10 switched off (its 9.weight column zeroed), to show what the G1 edit is worth.
Usage: python work/analysis/critic/c20_make.py"""
import numpy as np

from crlib import HERE, ROOT, load_weights, PROTECTED

b = load_weights(ROOT / "base.npz")
t2 = load_weights(ROOT / "work" / "try2.npz")


def save(name, w):
    for k, v in w.items():
        assert v.dtype == np.float32 and v.shape == b[k].shape and np.isfinite(v).all(), k
    assert set(w) == set(b)
    assert all(w[k].tobytes() == b[k].tobytes() for k in PROTECTED)
    np.savez(HERE / f"cand_{name}.npz", **w)
    diff = {k: int((w[k] != t2[k]).sum()) for k in w if (w[k] != t2[k]).any()}
    print(f"cand_{name}.npz: entries changed vs try2 {diff}")


def gate(w, veto):
    w["7.weight"][14, :] = t2["7.weight"][367, :]
    w["7.bias"][14] = t2["7.bias"][367] - np.float32(8.0)
    w["9.weight"][:, 14] = 0.0
    w["9.weight"][3, 14] = np.float32(-veto)


w = {k: v.copy() for k, v in t2.items()}
gate(w, 4.0)
save("T4g8", w)

w2 = {k: v.copy() for k, v in t2.items()}
gate(w2, 4.5)
w2["7.bias"][10] = t2["7.bias"][139] - np.float32(11.0)
assert np.array_equal(w2["7.weight"][10], t2["7.weight"][139])
save("T4t11g8", w2)

w3 = {k: v.copy() for k, v in t2.items()}
w3["9.weight"][:, 10] = 0.0
save("noT4", w3)
print("unit 10 bias try2 / T4t11g8:", t2["7.bias"][10], w2["7.bias"][10], " b139:", t2["7.bias"][139],
      " unit 14 bias:", w["7.bias"][14], " b367:", t2["7.bias"][367])
