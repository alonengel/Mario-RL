"""Greedy non-A choices 1-4 decisions after a jump press (the network cutting its own jump), with unit activations.
python selfcuts.py CALLDIR units"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d = sys.argv[1]
units = [int(s) for s in sys.argv[2].split(",")]
t = np.load(f"{d}/trace.npz")
ep, act, xb, q, rnd, H = t["episode"], t["action"], t["x_before"], t["q"], t["random"], t["hidden"].astype(np.float32)
n = len(ep)
same = np.r_[False, ep[1:] == ep[:-1]]
still = same & np.r_[False, xb[1:] == xb[:-1]]
cut, hold = [], []
for s in range(1, n):
    if same[s] and HAS_A[act[s]] and not HAS_A[act[s - 1]]:
        for j in range(s + 1, min(n, s + 5)):
            if ep[j] != ep[s] or still[j]:
                break
            if rnd[j]:
                break
            if HAS_A[act[j]]:
                hold.append(j)
            else:
                cut.append((j, j - s))
                break
ci = np.array([c for c, _ in cut])
hi = np.array(hold)
print(f"greedy cuts at phase 1-4: {len(ci)}  (phase counts {sorted(Counter(p for _, p in cut).items())});  greedy holds: {len(hi)}")
print("cut actions:", Counter(S[a] for a in act[ci]).most_common(8))
qq = q[ci]
gapA = qq.max(1) - np.max(qq[:, HAS_A], axis=1)
print("cut: gap to best A-action quantiles 25/50/75:", np.round(np.percentile(gapA, [25, 50, 75]), 2))
for h in units:
    print(f"h{h:3d}  at cuts: mean {H[ci, h].mean():5.1f} frac>0 {(H[ci, h] > 0).mean():.2f} | at holds: mean {H[hi, h].mean():5.1f} frac>0 {(H[hi, h] > 0).mean():.2f}")
