"""Per-decision dump of a game in a call with the copy-unit activations and what each one decides.
Columns: step, x, state, feet, action taken (* = random), try2-greedy of that call's network, a_pref, active copy
units (h) and source pre-activations, units that decide the greedy action.
Usage: python work/analysis/critic/c15_dump.py CALL EP [FROM TO]"""
import sys

import numpy as np

from crlib import load, nets, COPIES, ZNAMES, SH, HA, CALL_NET

call, ep = int(sys.argv[1]), int(sys.argv[2])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
W = nets()
net = CALL_NET[call] if call >= 2 else "try2"
w = W[net]
W9 = w["9.weight"].astype(np.float64)
d = load(call)
pre = d["pre2"].astype(np.float64)
Q = d[f"Q_{net}"].astype(np.float64)
m = np.flatnonzero((d["episode"] == ep) & (d["step"] >= lo) & (d["step"] <= hi))
print(f"call {call} ep {ep} (network {net}), max x {d['res']['episodes'][ep]['max_x']}, "
      f"end {d['res']['episodes'][ep]['end']}")
for i in m:
    g = Q[i].argmax()
    ap = Q[i, HA].max() - Q[i, ~HA].max()
    st = "gnd" if d["on_ground"][i] else ("asc" if d["ascending"][i] else ("desc" if d["descending"][i] else "air"))
    act = []
    dec = []
    for u, (src, T, push) in COPIES.items():
        h = max(pre[i, u], 0)
        if h > 0:
            act.append(f"u{u}={h:.1f}")
            q0 = Q[i] - h * W9[:, u]
            if q0.argmax() != g:
                dec.append(f"u{u}({SH[q0.argmax()]}->{SH[g]})")
    e1 = 0.20 * max(pre[i, 367], 0)
    q0 = Q[i].copy()
    q0[2] -= e1
    if q0.argmax() != g:
        dec.append(f"E1({SH[q0.argmax()]}->{SH[g]})")
    print(f"s{d['step'][i]:3d} x{d['x_before'][i]:5d} {ZNAMES[d['zone'][i]]:7s} {st:4s} feet{d['mario_row_bottom'][i]:3d} "
          f"took {SH[d['action'][i]]:>3s}{'*' if d['random'][i] else ' '} greedy {SH[g]:>3s} aP{ap:+6.2f} "
          f"qmax {Q[i].max():6.1f} | pre37 {pre[i, 37]:6.2f} pre139 {pre[i, 139]:6.2f} pre189 {pre[i, 189]:6.2f} | "
          + " ".join(act) + ("  DECIDES " + " ".join(dec) if dec else ""))
