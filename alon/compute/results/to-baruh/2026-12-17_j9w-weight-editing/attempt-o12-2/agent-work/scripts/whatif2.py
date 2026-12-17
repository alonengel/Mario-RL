"""Flips of an edited network by context (jump phase k after an A press / ground run / still).
python whatif2.py CALLDIR FEATS EDITED.npz"""
import sys
from collections import Counter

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
n = len(ep)
same = np.r_[False, ep[1:] == ep[:-1]]
still = same & np.r_[False, xb[1:] == xb[:-1]]
phase = np.full(n, -1)
for s in range(1, n):
    if same[s] and HAS_A[act[s]] and not HAS_A[act[s - 1]]:
        phase[s] = 0
        for j in range(s + 1, min(n, s + 16)):
            if ep[j] != ep[s] or not HAS_A[act[j - 1]]:
                break
            phase[j] = j - s
q0 = t["q"][idx]
a0, a1 = q0.argmax(1), q1.argmax(1)
ch = a0 != a1
ph = phase[idx]
st = still[idx]
print(f"changes {ch.sum()} of {len(idx)}")
for name, m in (("still", st), ("jump phase 0 (A press)", (ph == 0) & ~st), ("jump phase 1-4", (ph >= 1) & (ph <= 4) & ~st),
                ("jump phase 5-8", (ph >= 5) & (ph <= 8) & ~st), ("jump phase 9-15", (ph >= 9) & ~st), ("other", (ph < 0) & ~st)):
    c = Counter(f"{S[a]}->{S[b]}" for a, b in zip(a0[ch & m], a1[ch & m]))
    print(f"  {name:24s}: {int((ch & m).sum()):4d} of {int(m.sum()):5d}  {c.most_common(6)}")
