"""Pipe-3 collateral of the no-brake candidate: recorded games (calls 0-4) that crossed pipe 3 in the air or on its
top (x 736-800), split by whether they made a Left decision there that the candidate would veto (greedy Left of the
recording network with pre227 > 16, x 736-800, feet <= 66), and the gap-3-4 outcome: died at x 776-898 (gap 3-4 /
pipe-4 base) vs reached pipe 4 (x > 898). Calls 1/2 share identical games up to their first difference, so the table
is also given for calls 0, 1, 3, 4 only (call 2 left out) as a rough de-duplication.
Usage: python p26_pipe3.py
"""
import numpy as np

from p1lib import CALLS, cache, load, HOLDS_L

tab = {}
for call in CALLS:
    c = cache(call)
    res, tr, z = load(call)
    rows = c["rows"]
    pos = {r: k for k, r in enumerate(rows)}
    for r in res["episodes"]:
        e = r["episode"]
        m = np.flatnonzero(tr["episode"] == e)
        xb = tr["x_before"][m]
        if xb.max() < 776:
            continue
        sel = [i for i in m if 736 <= tr["x_before"][i] <= 800 and 0 <= z["mario_row_bottom"][i] <= 66]
        if not sel:
            continue
        veto = any(HOLDS_L[tr["action"][i]] and not tr["random"][i] and i in pos and c["pre"][pos[i], 227] > 16
                   for i in sel)
        lefts = sum(1 for i in sel if HOLDS_L[tr["action"][i]] and not tr["random"][i])
        died34 = r["max_x"] <= 898 and r["end"] == "died"
        tab.setdefault(call, []).append((e, veto, lefts, died34, r["max_x"]))
for label, calls in (("calls 0-4", CALLS), ("calls 0,1,3,4", (0, 1, 3, 4))):
    print(f"\n{label}:")
    for v in (True, False):
        s = [t for cc in calls for t in tab.get(cc, []) if t[1] == v]
        if s:
            print(f"  {'braking the candidate vetoes' if v else 'no such braking         '}: {len(s):3d} games over pipe 3, "
                  f"died in gap 3-4 / at pipe 4 {sum(t[3] for t in s):3d} ({100 * np.mean([t[3] for t in s]):.0f} %)")
for cc in CALLS:
    print(f"call {cc}: " + " ".join(f"e{t[0]}{'V' if t[1] else '-'}{'D' if t[3] else 'p'}" for t in tab.get(cc, [])))
print("(V = vetoed braking present, D = died in gap 3-4 / at pipe 4, p = passed)")
