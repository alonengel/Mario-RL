"""In a call made with the R-bias network: decisions where R was greedy only thanks to the bias, by context.
python rcuts.py CALLDIR BIAS"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, bias = sys.argv[1], float(sys.argv[2])
t = np.load(f"{d}/trace.npz")
ep, act, xb, q, rnd = t["episode"], t["action"], t["x_before"], t["q"], t["random"]
n = len(ep)
same = np.r_[False, ep[1:] == ep[:-1]]
still = same & np.r_[False, xb[1:] == xb[:-1]]
phase = np.full(n, -1)
for s in range(1, n):
    if same[s] and HAS_A[act[s]] and not HAS_A[act[s - 1]]:
        for j in range(s + 1, min(n, s + 9)):
            if ep[j] != ep[s]:
                break
            phase[j] = j - s
            if not HAS_A[act[j]]:
                break
q0 = q.copy()
q0[:, 1] -= bias
raw = q0.argmax(1)
byb = (act == 1) & ~rnd & (raw != 1)
print(f"R chosen thanks to bias: {byb.sum()} (still {int((byb & still).sum())}, moving {int((byb & ~still).sum())})")
m = byb & (phase >= 1) & ~still
print(f"  ... right after an A press (phase 1-8, cutting the jump): {m.sum()}; raw choice was: {Counter(S[a] for a in raw[m]).most_common(6)}")
print("  by x:", sorted(Counter(int(x) // 100 * 100 for x in xb[m]).items()))
print("  phase:", sorted(Counter(phase[m].tolist()).items()))
