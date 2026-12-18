"""Unique landing observations (first observation on a surface after being one or two rows higher) at which
action 1 was applied: did a jump start? Any surface (solid below Mario), not only the ground."""
import sys
from collections import defaultdict
import numpy as np
from analyze import load, mario_pos
seen = {}
for call in sys.argv[1:]:
    t, r = load(call)
    ep, act, rnd, pic, x, step = t["episode"], t["action"], t["random"], t["picture"], t["x_before"], t["step"]
    pos = [mario_pos(p) for p in pic]
    n = len(ep)
    for i in range(3, n - 2):
        if not (ep[i - 3] == ep[i] == ep[i + 2]):
            continue
        p = pos[i - 3:i + 3]
        if any(q is None for q in p):
            continue
        rows = [q[0] for q in p]
        r3 = rows[3]
        if r3 >= 12 or pic[i][r3 + 1, p[3][1]] != 1:          # must have solid below now
            continue
        drop = r3 - rows[2]
        if drop not in (1, 2) or act[i] != 1:
            continue
        # was A released in the decision before (otherwise no jump can start)?
        if act[i - 1] == 1:
            continue
        key = (int(ep[i]), int(step[i]), int(x[i]))
        jumped = rows[4] == r3 - 1
        seen[key] = (drop, "".join(format(v, "x") for v in rows[:4]), jumped, bool(rnd[i]), int(call))
tab = defaultdict(lambda: [0, 0])
for k, (drop, rows, jumped, rnd, call) in sorted(seen.items()):
    tab[drop][0 if jumped else 1] += 1
    print(f"ep {k[0]:2d} s{k[1]:4d} x{k[2]:5d} drop {drop} rows {rows} random {rnd} jumped {jumped} (call {call})")
for d in sorted(tab):
    print("drop of", d, "row(s) in the last decision: jump started", tab[d][0], "not", tab[d][1])
