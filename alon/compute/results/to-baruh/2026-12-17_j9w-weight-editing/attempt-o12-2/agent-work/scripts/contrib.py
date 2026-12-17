"""Per-unit contribution to Q[a] - Q[b] in still states at pipe faces vs left edges.
python contrib.py CALLDIR[,CALLDIR] WEIGHTS.npz a b"""
import sys

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
w = dict(np.load(sys.argv[2]))
a, b = int(sys.argv[3]), int(sys.argv[4])
dw = w["9.weight"][a] - w["9.weight"][b]
H, X, ST = [], [], []
for d in sys.argv[1].split(","):
    t = np.load(f"{d}/trace.npz")
    ep, xb = t["episode"], t["x_before"]
    st = np.r_[False, (ep[1:] == ep[:-1]) & (xb[1:] == xb[:-1])]
    H.append(t["hidden"].astype(np.float32)); X.append(xb); ST.append(st)
H, X, ST = np.concatenate(H), np.concatenate(X), np.concatenate(ST)
face = ST & (((X >= 718) & (X <= 723)) | ((X >= 894) & (X <= 899)) | ((X >= 590) & (X <= 595)))
edge = ST & (((X >= 608) & (X <= 619)) | ((X >= 808) & (X <= 819)))
print(f"Q[{S[a]}]-Q[{S[b]}] bias part {w['9.bias'][a] - w['9.bias'][b]:.3f}")
for name, m in (("face", face), ("edge", edge)):
    c = H[m] * dw
    tot = c.sum(1) + w["9.bias"][a] - w["9.bias"][b]
    print(f"{name}: n={m.sum()}  mean total diff {tot.mean():.3f}")
    mc = c.mean(0)
    o = np.argsort(-np.abs(mc))[:8]
    print("   " + "  ".join(f"h{h}:{mc[h]:+.2f}(act {H[m, h].mean():.1f})" for h in o))
