"""All decisions at ground level (feet row 70-74) in the run-up to each pit, both calls.
Last standing x before the pit: small Mario's feet probes are at x+3 and x+12, so he stands on the last ground block
while x + 3 <= pit_left - 1, i.e. x <= pit_left - 4 (1100 for pit 1, 1372 for pit 2).
Prints per row: call ep step x dist(=last_stand - x) a_held_prev action(* random) greedy a_pref gap qmax.
Usage: python ground_rows.py"""
import numpy as np
from pitlib import load, SHORT, PIT1, PIT2, HOLDS_A

for pit, (L, R) in (("pit1", PIT1), ("pit2", PIT2)):
    last = L - 4
    print(f"\n===== {pit}: gap [{L},{R}), last standing x {last}; rows with x in [{last-130}, {last+12}] at ground level")
    for call in (0, 1):
        res, tr, z = load(call)
        xb = tr["x_before"]
        rb = z["mario_row_bottom"]
        sel = (xb >= last - 130) & (xb <= last + 12) & (rb >= 70) & (rb <= 74)
        for i in np.flatnonzero(sel):
            q = tr["q"][i]
            g = int(np.argmax(q))
            print(f"c{call} ep{tr['episode'][i]:3d} s{tr['step'][i]:4d} x {xb[i]:5d} dist {last - xb[i]:4d} feet {rb[i]:2d} "
                  f"Aprev {z['a_held_prev'][i]:2d} act {SHORT[tr['action'][i]]:4s}{'*' if tr['random'][i] else ' '} "
                  f"greedy {SHORT[g]:4s} a_pref {z['a_pref'][i]:+7.2f} gap {z['qgap'][i]:5.2f} qmax {z['qmax'][i]:6.1f}")
