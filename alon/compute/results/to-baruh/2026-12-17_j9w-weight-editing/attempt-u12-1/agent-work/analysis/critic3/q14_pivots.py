"""Interference of step 4 with the earlier steps, calls 0-5.
Earlier edits (try3 vs base): E1 (unit 367's R+A weight +0.2), C1 (unit 0), T1 (unit 7), T2 (unit 1), T3 (unit 2),
T4+E10 (unit 10), E122 (unit 122's A weight +0.6), E4 (unit 4). A "pivot" of an earlier edit is a non-random row where
removing that edit alone from try3 changes try3's greedy action. For each edit and call: pivots, and how many keep the
same greedy action under try4 (step 4 does not override them). Overridden pivots are listed with the deciding step-4 edit.
Also: rows decided by step 4 (try4 greedy != try3 greedy) per call and zone.
Usage: python work/analysis/critic3/q14_pivots.py"""
import numpy as np

from q00_lib import load, nets, edit_term, SH, ZNAMES, state_str

W = nets(["base", "try3"])
Wb = W["base"]["9.weight"].astype(np.float64)
W3 = W["try3"]["9.weight"].astype(np.float64)
dcol = W3 - Wb
units = {"E1": [367], "C1": [0], "T1": [7], "T2": [1], "T3": [2], "T4+E10": [10], "E122": [122], "E4": [4]}
other = sorted(set(np.flatnonzero(np.abs(dcol).sum(0) > 0)) - {u for v in units.values() for u in v})
print(f"9.weight columns that differ between base and try3: {sorted(np.flatnonzero(np.abs(dcol).sum(0) > 0))}; "
      f"unassigned {other}")
copies = {0, 7, 1, 2, 10, 4}
for call in range(6):
    d = load(call)
    h = np.maximum(d["pre4"].astype(np.float64), 0)
    q3 = d["Q_try3"].astype(np.float64)
    q4 = d["Q_try4"].astype(np.float64)
    g3, g4 = q3.argmax(1), q4.argmax(1)
    nr = ~d["random"]
    tU, tG = edit_term(d, "U12"), edit_term(d, "G1R")
    line = []
    for name, us in units.items():
        t = np.zeros_like(q3)
        for u in us:
            col = W3[:, u] if u in copies else dcol[:, u]
            t += h[:, [u]] * col[None, :]
        piv = nr & ((q3 - t).argmax(1) != g3)
        kept = piv & (g4 == g3)
        line.append(f"{name} {kept.sum()}/{piv.sum()}")
        for i in np.flatnonzero(piv & (g4 != g3)):
            who = [n for n, tt in (("U12", tU), ("G1R", tG)) if (q4[i] - tt[i]).argmax() != g4[i]]
            print(f"   c{call} {name:6s} pivot overridden: e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:4d} "
                  f"{ZNAMES[d['zone'][i]]:7s} {state_str(d, i):4s} Ap{d['a_held_prev'][i]:2d} try3 {SH[g3[i]]:>3s} "
                  f"(try3 w/o {name}: {SH[(q3[i] - t[i]).argmax()]}) -> try4 {SH[g4[i]]:>3s} by {','.join(who)}")
    ch = nr & (g4 != g3)
    zs = ", ".join(f"{ZNAMES[z]} {(ch & (d['zone'] == z)).sum()}" for z in range(len(ZNAMES)) if (ch & (d['zone'] == z)).any())
    print(f"call {call}: pivots kept by try4 (kept/total): {'; '.join(line)} | step-4 changes {ch.sum()} ({zs})")
