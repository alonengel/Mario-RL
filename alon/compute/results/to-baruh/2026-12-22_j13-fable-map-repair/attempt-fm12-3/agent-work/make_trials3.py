"""Trial: step-3 candidate with a bias against the B button (walk instead of run)."""
import numpy as np
from edits import *
w = dict(np.load("work/step3.npz"))
w = {k: v.copy() for k, v in w.items()}
for a in (3, 4, 8, 9):
    w["8.bias"][a] -= np.float32(3.0)
save(w, "work/t3walk.npz")
