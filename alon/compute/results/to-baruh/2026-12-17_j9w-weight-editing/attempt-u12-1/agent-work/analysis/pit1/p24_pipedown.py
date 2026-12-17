"""Down (action 10) while standing on top of pipe 4 (x 908-944, feet row 47-52) in the recorded games of calls 0-4,
and what happened next (x and feet of the next decisions). Also counts Down on top of pipes 1-3 for comparison.
Usage: python p24_pipedown.py
"""
import numpy as np

from p1lib import CALLS, load, SHORT

PIPES = {"pipe1": (440, 480, 58, 63), "pipe2": (600, 640, 53, 57), "pipe3": (728, 768, 47, 52), "pipe4": (904, 944, 47, 52)}
for call in CALLS:
    res, tr, z = load(call)
    xb, act, rb, ep, st = tr["x_before"], tr["action"], z["mario_row_bottom"], tr["episode"], tr["step"]
    for name, (lo, hi, f0, f1) in PIPES.items():
        m = np.flatnonzero((act == 10) & (xb >= lo) & (xb <= hi) & (rb >= f0) & (rb <= f1))
        if name != "pipe4":
            print(f"call {call} {name}: Down on top {len(m)}")
            continue
        print(f"call {call} {name}: Down on top {len(m)}")
        for i in m:
            nxt = [j for j in range(i + 1, min(i + 5, len(xb))) if ep[j] == ep[i]]
            print(f"   e{ep[i]} s{st[i]} x {xb[i]} feet {rb[i]} {'random' if tr['random'][i] else 'greedy'} -> next: " +
                  " ".join(f"{SHORT[act[j]]}@{xb[j]}/{rb[j]}" for j in nxt) + f" | game max {res['episodes'][ep[i]]['max_x']}")
