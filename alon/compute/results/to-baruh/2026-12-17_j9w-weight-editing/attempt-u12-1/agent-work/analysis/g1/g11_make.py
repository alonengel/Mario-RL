"""Build candidate networks on top of work/try1.npz (full float32 weight files, all arrays; protected arrays bit-identical).
Each edit is a hand-designed change; its size is argued in the report from statistics (no search, no fitting).
Usage: python work/analysis/g1/g11_make.py NAME [NAME ...]      (NAME from EDITS; 'list' prints them)
Writes work/analysis/g1/cand_NAME.npz and prints the changed entries relative to try1."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import try1, PROTECTED, A_ACT  # noqa: E402

RB = 3


def push_rb(u, d):
    def f(w):
        w["9.weight"][RB, u] += np.float32(d)
        return w
    return f


def lower_a(u, d):
    def f(w):
        w["9.weight"][A_ACT, u] -= np.float32(d)
        return w
    return f


def thr_copy(dead, src, t, col):
    """dead unit `dead` := relu(pre_src - t); its 9.weight column = `col` (dict action -> weight), all else 0."""
    def f(w):
        w["7.weight"][dead, :] = w["7.weight"][src, :]
        w["7.bias"][dead] = w["7.bias"][src] - np.float32(t)
        w["9.weight"][:, dead] = 0.0
        for a, v in col.items():
            w["9.weight"][a, dead] = np.float32(v)
        return w
    return f


def r7(w):
    w["9.weight"][3, 122] += np.float32(0.15)
    w["9.weight"][4, 26] += np.float32(0.8)
    return w


EDITS = {
    # exploratory measurements (graded edits on an existing unit's column)
    "x37rb25": ("9.weight[RB,37] += 0.25 (unit 37 votes run-without-A)", push_rb(37, 0.25)),
    "x37rb15": ("9.weight[RB,37] += 0.15", push_rb(37, 0.15)),
    "x37a25": ("9.weight[A actions,37] -= 0.25", lower_a(37, 0.25)),
    # landing release: thresholded copy of unit 139 in dead unit 10, voting R+B (run right with B, A released)
    "L139a": ("unit 10 := relu(pre139 - 12), 9.weight[RB,10] = 2.0", thr_copy(10, 139, 12.0, {RB: 2.0})),
    "L139b": ("unit 10 := relu(pre139 - 4), 9.weight[RB,10] = 2.0", thr_copy(10, 139, 4.0, {RB: 2.0})),
    # round-1 reference (units report R7) rebuilt on try1
    "R7": ("9.weight[RB,122] += 0.15; 9.weight[RAB,26] += 0.8 (round-1 R7 on try1)", r7),
}


def build(name):
    desc, f = EDITS[name]
    w0 = try1()
    w = f({k: v.copy() for k, v in w0.items()})
    for k, v in w.items():
        assert v.dtype == np.float32, k
        assert v.shape == w0[k].shape, k
    for k in PROTECTED:
        assert np.array_equal(w[k], w0[k]), k
    np.savez(HERE / f"cand_{name}.npz", **w)
    print(f"cand_{name}.npz: {desc}")
    for k in w:
        idx = np.flatnonzero(w[k].ravel() != w0[k].ravel())
        if len(idx):
            print(f"   {k}: {len(idx)} entries changed vs try1; L2 of change {np.linalg.norm((w[k].ravel()-w0[k].ravel())[idx]):.4f}")


if __name__ == "__main__":
    names = sys.argv[1:]
    if names == ["list"]:
        for k, (desc, _) in EDITS.items():
            print(f"{k}: {desc}")
    else:
        for n in names:
            build(n)
