"""Step 5 = step 4 + 'when the hidden layer is silent, run right and jump instead of going left'.
Small weights on the four units that are (almost) the only ones on in silent states."""
import numpy as np

from make4 import build as build4

RAB = 4
SILENT = {487: 0.04, 457: 0.20, 204: 0.15, 185: 0.20}   # added to W8[right+A+B, unit]


def build():
    w = build4()
    for u, v in SILENT.items():
        w["8.weight"][RAB, u] += np.float32(v)
    return w


if __name__ == "__main__":
    from sim import report

    w = build()
    np.savez("work/try5.npz", **w)
    report(w, 4)
