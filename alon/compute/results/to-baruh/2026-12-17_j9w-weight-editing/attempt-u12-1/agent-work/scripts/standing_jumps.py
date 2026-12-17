"""Jumps started at a pipe base: rows where Mario is at x in [LO, HI] with x unchanged over the previous
decision (standing / blocked), the previous action did not hold A and the current action holds A.
Report the next decisions' x and actions, and whether x later exceeds CLEAR.
Usage: python standing_jumps.py CALL LO HI CLEAR"""
import sys
import numpy as np
from util import load_call, NAMES

call, lo, hi, clear = map(int, sys.argv[1:5])
res, tr = load_call(call)
ep, st, xb, act = tr["episode"], tr["step"], tr["x_before"], tr["action"]
A = {2, 4, 5, 7, 9}
n = len(ep)
found = 0
for i in range(2, n - 1):
    if ep[i] != ep[i - 1] or st[i] != st[i - 1] + 1 or ep[i - 2] != ep[i]:
        continue
    if not (lo <= xb[i] <= hi) or abs(int(xb[i]) - int(xb[i - 1])) > 1:
        continue
    if act[i - 1] in A or act[i] not in A:
        continue
    found += 1
    j = np.arange(i, min(i + 12, n))
    j = j[ep[j] == ep[i]]
    seq = " ".join(f"{NAMES[act[k]]}{'*' if tr['random'][k] else ''}@{xb[k]}" for k in j)
    later = xb[(ep == ep[i]) & (st > st[i]) & (st <= st[i] + 30)]
    ok = later.size and later.max() > clear
    print(f"ep {ep[i]:2d} step {st[i]:4d} prev {NAMES[act[i-1]]}{'*' if tr['random'][i-1] else ''} -> {seq} | max x next 30: {later.max() if later.size else -1} {'CLEARED' if ok else ''}")
print("found", found)
