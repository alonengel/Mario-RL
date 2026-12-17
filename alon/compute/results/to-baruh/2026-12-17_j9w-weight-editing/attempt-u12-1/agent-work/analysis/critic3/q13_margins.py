"""Margins of the step-4 edits (resize questions), calls 0-5 (call 5 on-policy).
U12: on rows it decides, the needed veto per unit = (best Left Q - best non-Left Q, without U12) / h12; the step-4 size
     is 3.0 per unit. Also the counts that a size of 2.0 or 4.0 would decide.
G1R: on rows it decides, the needed push = Q[greedy without G1R] - Q[R+B] (without G1R); the applied push (<= 11.5).
     On G1R-active rows it does not decide: the extra push that would flip them (Q4[greedy] - Q4[R+B]).
Usage: python work/analysis/critic3/q13_margins.py"""
import numpy as np

from q00_lib import load, edit_term, HL, HA, SH, ZNAMES, state_str

for call in range(6):
    d = load(call)
    q4 = d["Q_try4"].astype(np.float64)
    g4 = q4.argmax(1)
    nr = ~d["random"]
    h12 = np.maximum(d["pre4"][:, 12].astype(np.float64), 0)
    q0 = q4 - edit_term(d, "U12")
    g0 = q0.argmax(1)
    lead = q0[:, HL].max(1) - q0[:, ~HL].max(1)
    m = nr & HL[g0] & (h12 > 0)
    need = np.where(m, lead / np.maximum(h12, 1e-9), np.nan)
    dec = m & (need < 3.0)
    print(f"call {call}: U12 on greedy-Left rows with h12 > 0: {m.sum()}; decided (need < 3.0) {dec.sum()}; "
          f"need quartiles {np.nanpercentile(need[dec], [25, 50, 75]).round(2) if dec.any() else '-'}, max "
          f"{np.nanmax(need[dec]) if dec.any() else float('nan'):.2f}; size 2.0 would decide {(m & (need < 2.0)).sum()}, "
          f"size 4.0 {(m & (need < 4.0)).sum()}")
    if call == 5:
        for i in np.flatnonzero(m & (need >= 1.5) & (need < 4.5)):
            print(f"     e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:4d} {ZNAMES[d['zone'][i]]:6s} "
                  f"{state_str(d, i):4s} h12 {h12[i]:5.2f} Left lead {lead[i]:5.2f} need/unit {need[i]:5.2f} "
                  f"{'decided' if need[i] < 3 else 'NOT decided'} try4 {SH[g4[i]]}")
    # G1R
    tg = edit_term(d, "G1R")
    qg0 = q4 - tg
    gg0 = qg0.argmax(1)
    act = d["pre4"][:, 5] > 0
    decg = act & nr & (gg0 != g4)
    nd = act & nr & (gg0 == g4) & (g4 != 3)
    for i in np.flatnonzero(decg | nd):
        needed = qg0[i, gg0[i]] - qg0[i, 3]
        extra = q4[i, g4[i]] - q4[i, 3]
        kind = "DECIDED" if decg[i] else "not decided"
        print(f"   G1R c{call} e{d['episode'][i]:2d} s{d['step'][i]:3d} x{d['x_before'][i]:4d} {state_str(d, i):4s} "
              f"Ap{d['a_held_prev'][i]:2d} pre122 {d['pre4'][i, 5] + 18.5:6.2f} push {tg[i, 3]:5.2f} | needed "
              f"{needed:6.2f} | {kind}: try4 {SH[g4[i]]} (w/o {SH[gg0[i]]}); extra push to flip {extra:6.2f}")
