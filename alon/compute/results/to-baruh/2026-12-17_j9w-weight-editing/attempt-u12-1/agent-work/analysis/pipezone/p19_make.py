"""Write candidate networks (full float32 weight files built on work/try1.npz) into this area as cand_<name>.npz and
check that the protected arrays are bit-identical to base.npz and that only the intended entries differ from try1.
Usage: python p19_make.py NAME [NAME ...]   (names below; 'all' for every one)"""
import sys
import numpy as np
from pzc import HERE, ROOT, load_weights

f32 = np.float32


def e1b(d):
    def make(w):
        w["9.weight"][2, 367] += f32(d)
        return w
    return make


def left367(d):
    def make(w):
        for a in (6, 7, 8, 9):
            w["9.weight"][a, 367] -= f32(d)
        return w
    return make


def tcopy(unit, src, thr, votes):
    """dead unit `unit` := relu(pre_src - thr); its 9.weight column = 0 except votes {action: weight}"""
    def make(w):
        w["7.weight"][unit, :] = w["7.weight"][src, :]
        w["7.bias"][unit] = w["7.bias"][src] - f32(thr)
        w["9.weight"][:, unit] = f32(0.0)
        for a, v in votes.items():
            w["9.weight"][a, unit] = f32(v)
        return w
    return make


def combo(*fs):
    def make(w):
        for f in fs:
            w = f(w)
        return w
    return make


CANDS = {
    "E1b06": ("E1 strengthened: 9.weight[2,367] += 0.06 (0.2344 -> 0.2944)", e1b(0.06)),
    "E1b10": ("E1 strengthened: 9.weight[2,367] += 0.10", e1b(0.10)),
    "L367_10": ("left veto on the stuck unit 367: 9.weight[6..9,367] -= 0.10", left367(0.10)),
    "E1b06_L367_10": ("E1b06 + L367_10", combo(e1b(0.06), left367(0.10))),
    "E1t6_25": ("dead unit 7 := relu(pre367 - 6), votes R+A +0.25", tcopy(7, 367, 6.0, {2: 0.25})),
    "E1t6_35": ("dead unit 7 := relu(pre367 - 6), votes R+A +0.35", tcopy(7, 367, 6.0, {2: 0.35})),
    "E1t7_35": ("dead unit 7 := relu(pre367 - 7), votes R+A +0.35", tcopy(7, 367, 7.0, {2: 0.35})),
}

names = list(CANDS) if sys.argv[1:] == ["all"] else sys.argv[1:]
base = load_weights(ROOT / "base.npz")
for name in names:
    desc, make = CANDS[name]
    w = make(load_weights(ROOT / "work" / "try1.npz"))
    t = load_weights(ROOT / "work" / "try1.npz")
    for k, v in w.items():
        assert v.dtype == np.float32 and v.shape == base[k].shape, k
        assert np.isfinite(v).all(), k
        if k not in ("7.weight", "7.bias", "9.weight", "9.bias"):
            assert v.tobytes() == base[k].tobytes(), f"protected array {k} changed"
    diff = {k: int(np.sum(w[k] != t[k])) for k in w if np.any(w[k] != t[k])}
    np.savez(HERE / f"cand_{name}.npz", **w)
    print(f"cand_{name}.npz: {desc}; entries different from try1: {diff}")
