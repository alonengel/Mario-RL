"""List flips outside jump sequences (new presses) for an edit: python otherflips.py CALLDIR FEATS EDITED.npz"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, fp, wp = sys.argv[1:4]
t = np.load(f"{d}/trace.npz")
f = np.load(fp)
idx, X = f["idx"], f["feats"].astype(np.float32)
w = dict(np.load(wp))
q1 = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0) @ w["9.weight"].T + w["9.bias"]
ep, act, xb = t["episode"], t["action"], t["x_before"]
a0 = t["q"][idx].argmax(1)
a1 = q1.argmax(1)
for k, i in enumerate(idx):
    if a0[k] != a1[k] and not HAS_A[act[i - 1]] and not HAS_A[a0[k]] and HAS_A[a1[k]]:
        print(f"ep {ep[i]:2d} step {t['step'][i]:4d} x {xb[i]:5d} prev {S[act[i - 1]]:>3s} {S[a0[k]]:>3s}->{S[a1[k]]:<3s} Qbest {t['q'][i].max():6.1f}")
