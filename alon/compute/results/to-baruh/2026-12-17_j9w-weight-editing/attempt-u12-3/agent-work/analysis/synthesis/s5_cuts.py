"""Jumps cut right after a fresh ground press: how often, where, margins, and u153 level."""
import numpy as np
from syn_common import load, NAMES, HAS_A

d = load()
rows, h, q = d["rows"], d["h"], d["q"]
ri = {r: i for i, r in enumerate(rows)}
W9 = d["w"]["9.weight"].astype(np.float64)
print("u153 W9 column centred:", " ".join(f"{NAMES[a]}:{W9[a,153]-W9[:,153].mean():+.3f}" for a in range(12)), "mean %.3f" % W9[:, 153].mean())
ep, x, act, prev, ph, rnd = d["ep"], d["x"], d["act"], d["prev"], d["phase"], d["rnd"]
qrec = d["qrec"]
out = []
for r in range(d["n"] - 1):
    if ph[r] == 0 and HAS_A[act[r]] and prev[r] >= 0 and not HAS_A[prev[r]] and ep[r + 1] == ep[r] and (r + 1) in ri:
        i = ri[r + 1]
        a1 = act[r + 1]
        qq = q[i]
        bestA = max(qq[a] for a in range(12) if HAS_A[a])
        bestN = max(qq[a] for a in range(12) if not HAS_A[a])
        out.append((ep[r], r - np.flatnonzero(ep == ep[r])[0], x[r], qrec[r].max(), NAMES[act[r]], NAMES[a1], rnd[r + 1], bestA - bestN, h[i, 153], h[i, 447]))
out = np.array(out, dtype=object)
hi = np.array([o[3] > 20 for o in out])
cut = np.array([not o[6] and o[7] < 0 for o in out])  # policy chose non-A right after the press
print("fresh ground presses with a recorded next row:", len(out), " Qmax>20:", hi.sum())
print("policy cut (non-A) at press+1: all", cut.sum(), " Qmax>20:", (cut & hi).sum())
print("\nQmax>20 cuts: ep pos x Qmax press next  A-lead(neg)  u153 u447")
for o in out[cut & hi]:
    print(f"  ep {o[0]:2d} pos {o[1]:4d} x {o[2]:5d} Q {o[3]:6.1f} {o[4]:6s} -> {o[5]:6s} lead {o[7]:6.2f}  u153 {o[8]:5.1f} u447 {o[9]:5.1f}")
held = (~cut) & hi & np.array([not o[6] for o in out])
lead = np.array([o[7] for o in out], float)
u153 = np.array([o[8] for o in out], float)
print("\nQmax>20 holds: n", held.sum(), " A-lead median %.2f p10 %.2f" % (np.median(lead[held]), np.percentile(lead[held], 10)),
      " u153 median %.1f" % np.median(u153[held]))
print("Qmax>20 cuts:  n", (cut & hi).sum(), " u153 median %.1f" % np.median(u153[cut & hi]))
