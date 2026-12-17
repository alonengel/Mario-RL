"""Build the gap-2-3 candidates on top of work/try2.npz (step 2). Full float32 weight sets, every array of base.npz;
protected arrays (0.*, 2.*, 4.*) bit-identical to base.npz (checked).

cand_g23_zoneveto.npz  ("veto Left everywhere except at the pipe-2 apex brake")
    9.bias[L, L+A, L+B, L+A+B] -= 5.0          (the try3a veto: no greedy Left anywhere in calls 0-2)
    unit 11 = relu(pre329 - 8.0), unit 12 = relu(pre329 - 9.0)   (thresholded copies of trained unit 329 in dead units)
    9.weight[L..L+A+B, 11] = +5.0, 9.weight[L..L+A+B, 12] = -5.0 (all other entries of columns 11, 12 = 0)
    => Left actions get -5 + 5*clip(h329 - 8, 0, 1): exactly try2 where h329 >= 9.0 (all 98 recorded apex-brake rows
       have h329 >= 9.05), exactly try3a where h329 <= 8 (every recorded row beyond pipe 3 has h329 <= 5.83, every row
       at x < 420 has h329 <= 8.58, see g11/g16).

cand_g23_zoneveto_LA.npz  (variant: the exemption is given only to the two brake actions L+A and L+B; L and L+A+B
    stay vetoed everywhere)
    same, but 9.weight[[7, 8], 11] = +2.0, 9.weight[[7, 8], 12] = -2.0 only.

Dead units 11, 12 (and 13) are checked to be 0 in every recorded observation of calls 0-3 under try2.
Usage: python work/analysis/gap23/g19_make.py"""
import numpy as np
from g23lib import HERE, ROOT, W_TRY2, base

LEFT = [6, 7, 8, 9]


def check_dead(units):
    for call in (0, 1, 2, 3):
        c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
        for u in units:
            assert c["pre"][:, u].max() < 0, (call, u, c["pre"][:, u].max())
    print(f"units {units}: pre-activation < 0 in every recorded observation of calls 0-3 (dead under try2)")


def build(name, exempt_actions, veto=5.0, src=329, t1=8.0, t2=9.0):
    w = {k: v.copy() for k, v in W_TRY2().items()}
    for a in LEFT:
        w["9.bias"][a] -= np.float32(veto)
    wt = np.float32(veto / (t2 - t1))
    for dst, thr, sign in ((11, t1, +1.0), (12, t2, -1.0)):
        w["7.weight"][dst, :] = w["7.weight"][src, :]
        w["7.bias"][dst] = w["7.bias"][src] - np.float32(thr)
        w["9.weight"][:, dst] = 0.0
        for a in exempt_actions:
            w["9.weight"][a, dst] = np.float32(sign) * wt
    b = base()
    assert set(w) == set(b)
    for k in b:
        assert w[k].dtype == np.float32 and w[k].shape == b[k].shape, k
        assert np.isfinite(w[k]).all(), k
        if k.split(".")[0] in ("0", "2", "4"):
            assert w[k].tobytes() == b[k].tobytes(), k
    t2w = W_TRY2()
    diff = {k: int((w[k] != t2w[k]).sum()) for k in w if (w[k] != t2w[k]).any()}
    np.savez(HERE / f"{name}.npz", **w)
    print(f"{name}: entries changed vs try2 {diff}; protected arrays identical to base.npz; weight per unit {wt}")


check_dead([11, 12, 13])
build("cand_g23_zoneveto", LEFT)
build("cand_g23_zoneveto_LA", [7, 8])
