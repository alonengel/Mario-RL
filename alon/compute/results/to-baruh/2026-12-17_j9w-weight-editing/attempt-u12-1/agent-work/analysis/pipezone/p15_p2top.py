"""Behaviour on top of pipe 2 (feet row <= 58, x 600..645, on the ground or just leaving it), both calls.
For every visit (consecutive rows on the top), prints the decisions (x, action, A held before, a_pref) and how Mario left:
jump from the top (jump_start on top), walk-off (no jump start), with the next landing x and A state.
Excludes the long time-limit traps (visits longer than 40 rows are summarised).
Usage: python p15_p2top.py CALL"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HERE

call = int(sys.argv[1])
res, tr, z = load(call)
ep, st, xb, act, rnd = tr["episode"], tr["step"], tr["x_before"].astype(int), tr["action"], tr["random"]
n = len(ep)
rowB = z["mario_row_bottom"].astype(int)
og = z["on_ground"].astype(bool)
ontop = og & (rowB <= 58) & (rowB >= 50) & (xb >= 600) & (xb <= 645)
i = 0
while i < n:
    if not ontop[i]:
        i += 1
        continue
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and (ontop[j + 1] or (not og[j + 1] and rowB[j + 1] <= 58 and xb[j + 1] <= 645 and j + 2 < n and ontop[j + 2])):
        j += 1
    e = ep[i]
    seg = np.arange(i, j + 1)
    # rows after leaving the top until the next landing
    k = j + 1
    while k < n and ep[k] == e and not og[k]:
        k += 1
    land = k if (k < n and ep[k] == e) else -1
    js = [t for t in range(i, min(j + 3, n)) if ep[t] == e and z["jump_start"][t]]
    if len(seg) > 40 or z["qmax"][i] < 10:   # left-edge trap rows (stuck, q<10) are skipped
        i = j + 1
        continue
    items = " ".join(f"{xb[t]}:{SHORT[act[t]]}{'*' if rnd[t] else ''}({z['a_pref'][t]:+.1f})" for t in seg)
    after = " ".join(f"{xb[t]}/{rowB[t]}:{SHORT[act[t]]}{'*' if rnd[t] else ''}" for t in range(j + 1, min(land + 1 if land > 0 else j + 6, j + 12)) if ep[t] == e)
    how = f"JUMP@{st[js[0]]} x{xb[js[0]]}" if js else "walk-off"
    lnd = f"land x {xb[land]} A-held {'Y' if HOLDS_A[act[land - 1]] else 'n'}" if land > 0 else "no landing (episode end)"
    print(f"ep {e:2d} s{st[i]}-{st[j]} arrive a_run {z['a_run'][i]} | {items} || {how}; then {after} || {lnd} [ep max {res['episodes'][e]['max_x']}]")
    i = j + 1
