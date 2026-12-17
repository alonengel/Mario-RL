"""What-if for the E4 threshold (unit 4 = relu(pre230 - T), Left -2.0 per unit), computed from the exact cache:
T = 31 (step 3) vs T = 28 (the largest pre230 on any greedy-Left row before pipe 3 is 26.12; a Left veto can only change
rows whose greedy action is Left, so this is the relevant ceiling, with a margin of 1.9).
For calls 0-4: rows whose try3 greedy changes, by zone, with flip types (Left removed, A-hold -> release, release -> A),
and every changed row at x 898-1000 (pipe-4 crossing) with state, feet row and the replacement action.
This is a linear what-if on recorded observations (no play); only one hand-chosen alternative threshold is evaluated.
Usage: python work/analysis/critic2/k23_e4_whatif.py [T]"""
import sys

import numpy as np

from k00_lib import load, nets, SH, HA, HL, ZNAMES, state_str

T = float(sys.argv[1]) if len(sys.argv) > 1 else 28.0
W3 = nets(["try3"])["try3"]["9.weight"].astype(np.float64)
col = W3[:, 4]
for call in range(5):
    d = load(call)
    pre = d["pre3"].astype(np.float64)
    h4_old = np.maximum(pre[:, 230] - 31.0, 0)
    h4_new = np.maximum(pre[:, 230] - T, 0)
    q3 = d["Q_try3"].astype(np.float64)
    qn = q3 + (h4_new - h4_old)[:, None] * col[None, :]
    g3, gn = q3.argmax(1), qn.argmax(1)
    nr = ~d["random"]
    ch = (g3 != gn) & nr
    zc = {}
    for i in np.flatnonzero(ch):
        zc[ZNAMES[d["zone"][i]]] = zc.get(ZNAMES[d["zone"][i]], 0) + 1
    fl = {"Left removed": int((ch & HL[g3] & ~HL[gn]).sum()), "A-hold->release": int((ch & HA[g3] & ~HA[gn]).sum()),
          "release->A": int((ch & ~HA[g3] & HA[gn]).sum())}
    pre_lo = ch & (d["x_before"] < 736)
    print(f"\n===== call {call}: T={T}: changed {ch.sum()} non-random rows {zc}; {fl}; changes before x 736: {pre_lo.sum()}")
    for i in np.flatnonzero(ch & (d["x_before"] >= 898) & (d["x_before"] < 1000)):
        print(f"     e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]} {state_str(d, i):4s} ft{d['mario_row_bottom'][i]:3d} "
              f"Ap{d['a_held_prev'][i]:2d} pre230 {pre[i,230]:.1f}: {SH[g3[i]]} -> {SH[gn[i]]} (rec {SH[d['action'][i]]}"
              f"{'*' if d['random'][i] else ''}); game max x {d['ep_max'][i]}")
