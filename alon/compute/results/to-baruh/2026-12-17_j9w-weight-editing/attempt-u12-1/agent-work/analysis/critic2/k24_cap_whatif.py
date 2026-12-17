"""What-if: cap the unit-122 A vote (E122) with a thresholded copy of 122 in a reserved dead unit,
h_cap = relu(pre122 - C), 9.weight[A, cap] = -0.6  ->  A vote = 0.6 * min(h122, C).
Computed linearly from the exact cache on all recorded observations of calls 0-4, against try3.
Prints per call: changed non-random rows by zone with flip types, and the rows changed outside the first Goomba.
Usage: python work/analysis/critic2/k24_cap_whatif.py C"""
import sys

import numpy as np

from k00_lib import load, SH, HA, HL, ZNAMES, state_str

C = float(sys.argv[1])
for call in range(5):
    d = load(call)
    pre = d["pre3"].astype(np.float64)
    q3 = d["Q_try3"].astype(np.float64)
    qn = q3.copy()
    qn[:, 5] -= 0.6 * np.maximum(pre[:, 122] - C, 0)
    g3, gn = q3.argmax(1), qn.argmax(1)
    ch = (g3 != gn) & ~d["random"]
    zc = {}
    for i in np.flatnonzero(ch):
        zc[ZNAMES[d["zone"][i]]] = zc.get(ZNAMES[d["zone"][i]], 0) + 1
    fl = {"A->noA": int((ch & HA[g3] & ~HA[gn]).sum()), "same-A": int((ch & HA[g3] & HA[gn]).sum()),
          "noL->L": int((ch & ~HL[g3] & HL[gn]).sum())}
    print(f"call {call}: cap C={C}: changed {ch.sum()} {zc} {fl}")
    for i in np.flatnonzero(ch):
        if d["zone"][i] != ZNAMES.index("G1") or HL[gn[i]] or (HA[g3[i]] and not HA[gn[i]]):
            print(f"     e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]} {ZNAMES[d['zone'][i]]} {state_str(d, i)} "
                  f"Ap{d['a_held_prev'][i]} h122 {max(pre[i,122], 0):.1f}: {SH[g3[i]]} -> {SH[gn[i]]}; max x {d['ep_max'][i]}")
