"""Grid for 'hold A while rising': unit set, weight c on right+A / right+A+B, optional bias against A."""
import numpy as np

from phases import phases

base = dict(np.load("base.npz"))
A = [2, 4, 5, 7, 9]
RA = [2, 4]
sets = {"clean8": [277, 289, 254, 503, 469, 402, 318, 113], "clean8+141": [277, 289, 254, 503, 469, 402, 318, 113, 141],
        "no318": [277, 289, 254, 503, 469, 402, 113]}
phases(base, title="baseline")
for name, units in sets.items():
    for c in (0.3, 0.6):
        for d in (0.0, 0.5, 1.0, 1.5):
            w = {k: v.copy() for k, v in base.items()}
            for u in units:
                w["8.weight"][RA, u] += np.float32(c)
            w["8.bias"][A] -= np.float32(d)
            phases(w, title=f"{name} c={c} biasA-{d}")
