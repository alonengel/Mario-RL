"""Design: 'hold A while Mario rises' through the units that are on while he rises."""
import numpy as np

from phases import phases

base = dict(np.load("base.npz"))
A = [2, 4, 5, 7, 9]
RA = [2, 4]
sets = {
    "B3": [503, 277, 469],
    "clean8": [277, 289, 254, 503, 469, 402, 318, 113],
    "groupA": [318, 277, 469, 289, 402, 263, 503, 189, 254],
    "wide13": [318, 277, 469, 289, 402, 263, 503, 189, 254, 158, 95, 232, 286],
}
phases(base, title="baseline")
for name, units in sets.items():
    for c in (0.3, 0.6):
        w = {k: v.copy() for k, v in base.items()}
        for u in units:
            w["8.weight"][RA, u] += np.float32(c)
        phases(w, title=f"{name} c={c} on R+A,R+A+B")
for name, units in sets.items():
    c, d = 0.6, 1.0
    w = {k: v.copy() for k, v in base.items()}
    for u in units:
        w["8.weight"][RA, u] += np.float32(c)
    w["8.bias"][A] -= np.float32(d)
    phases(w, title=f"{name} c={c}, bias A -{d}")
