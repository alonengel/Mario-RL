"""Hand-designed candidate edits (each a function base-weights -> edited weights, float32 kept).
Action ids: 0 noop, 1 R, 2 R+A, 3 R+B, 4 R+A+B, 5 A, 6 L, 7 L+A, 8 L+B, 9 L+A+B, 10 down, 11 up."""
import numpy as np


def needs_forward(w1, w0):
    return any(not np.array_equal(w1[k], w0[k]) for k in ("7.weight", "7.bias"))


def _add(w, key, idx, delta):
    a = w[key].copy()
    a[idx] = a[idx] + np.float32(delta)
    w[key] = a.astype(np.float32)
    return w


def c153(delta, acts=(4,)):
    def f(w):
        for a in acts:
            w = _add(w, "9.weight", (a, 153), delta)
        return w
    return f


def thr153(T, delta, slot=0, acts=(4,)):
    """Dead unit `slot` (zero on every recorded row) becomes relu(pre153 - T): 7.weight[slot] = 7.weight[153],
    7.bias[slot] = 7.bias[153] - T; its 9.weight column is set to 0 except +delta for the actions in `acts`."""
    def f(w):
        W7, b7, W9 = w["7.weight"].copy(), w["7.bias"].copy(), w["9.weight"].copy()
        W7[slot] = W7[153]
        b7[slot] = b7[153] - np.float32(T)
        W9[:, slot] = 0.0
        for a in acts:
            W9[a, slot] = np.float32(delta)
        w["7.weight"], w["7.bias"], w["9.weight"] = W7.astype(np.float32), b7.astype(np.float32), W9.astype(np.float32)
        return w
    return f


CANDS = {
    "u153_rab_010": ("9.weight[4,153] += 0.10 (R+A+B gets +0.10 per unit of h153)", c153(0.10)),
    "u153_rab_015": ("9.weight[4,153] += 0.15", c153(0.15)),
    "u153_rab_020": ("9.weight[4,153] += 0.20", c153(0.20)),
    "u153_ra_rab_015": ("9.weight[2,153] and [4,153] += 0.15", c153(0.15, (2, 4))),
    "thr153_T12_d030": ("dead unit 0 := relu(pre153 - 12), 9.weight[:,0] = 0 except [4,0] = 0.30", thr153(12, 0.30)),
    "thr153_T12_d040": ("dead unit 0 := relu(pre153 - 12), 9.weight[:,0] = 0 except [4,0] = 0.40", thr153(12, 0.40)),
    "thr153_T8_d020": ("dead unit 0 := relu(pre153 - 8), 9.weight[:,0] = 0 except [4,0] = 0.20", thr153(8, 0.20)),
    "thr153_T12_d035": ("dead unit 0 := relu(pre153 - 12), 9.weight[:,0] = 0 except [4,0] = 0.35", thr153(12, 0.35)),
}
