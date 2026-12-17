"""Activations of chosen units in bias-caused jump cuts vs still states vs all bias-R moving states.
python rcutunits.py CALLDIR BIAS units"""
import sys

import numpy as np

HAS_A = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
d, bias = sys.argv[1], float(sys.argv[2])
units = [int(s) for s in sys.argv[3].split(",")]
t = np.load(f"{d}/trace.npz")
ep, act, xb, q, rnd, H = t["episode"], t["action"], t["x_before"], t["q"], t["random"], t["hidden"].astype(np.float32)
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
q0 = q.copy(); q0[:, 1] -= bias
byb = (act == 1) & ~rnd & (q0.argmax(1) != 1)
cut = byb & (phase >= 1) & ~still
esc = byb & still
mov = byb & ~still & (phase < 1)
print(f"cuts {cut.sum()}  still-escapes {esc.sum()}  other moving bias-R {mov.sum()}")
for h in units:
    print(f"h{h:3d}  cut: mean {H[cut, h].mean():5.1f} frac>0 {(H[cut, h] > 0).mean():.2f} | still: mean {H[esc, h].mean():5.1f} frac>0 {(H[esc, h] > 0).mean():.2f}"
          f" | other: mean {H[mov, h].mean():5.1f} frac>0 {(H[mov, h] > 0).mean():.2f}")
