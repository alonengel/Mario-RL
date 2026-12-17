"""Decisions that differ between two networks on the recorded states of a call.
python cmpnets.py CALLDIR FEATS NET_A.npz NET_B.npz"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, fp, pa, pb = sys.argv[1:5]
t = np.load(f"{d}/trace.npz")
f = np.load(fp)
idx, X = f["idx"], f["feats"].astype(np.float32)


def qs(p):
    w = dict(np.load(p))
    return np.maximum(X @ w["7.weight"].T + w["7.bias"], 0) @ w["9.weight"].T + w["9.bias"]


qa, qb = qs(pa), qs(pb)
aa, ab = qa.argmax(1), qb.argmax(1)
ch = np.flatnonzero(aa != ab)
print(f"{len(ch)} of {len(idx)} decisions differ: {Counter(f'{S[aa[k]]}->{S[ab[k]]}' for k in ch).most_common(10)}")
for k in ch:
    i = idx[k]
    print(f"  ep {t['episode'][i]:2d} step {t['step'][i]:4d} x {t['x_before'][i]:5d} {S[aa[k]]:>3s}->{S[ab[k]]:<3s} Qbest {qa[k].max():6.1f}")
