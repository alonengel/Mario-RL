"""Per game: first decision where call B differs from call A (action or x), and the outcome change.
python diverge.py CALL_A CALL_B"""
import sys

import numpy as np

from common import NAMES, load_trace

ta, ra = load_trace(int(sys.argv[1]))
tb, rb = load_trace(int(sys.argv[2]))
for ea, eb in zip(ra["episodes"], rb["episodes"]):
    e = ea["episode"]
    ia, ib = np.flatnonzero(ta["episode"] == e), np.flatnonzero(tb["episode"] == e)
    n = min(len(ia), len(ib))
    diff = np.flatnonzero((ta["action"][ia[:n]] != tb["action"][ib[:n]]) | (ta["x_before"][ia[:n]] != tb["x_before"][ib[:n]]))
    if len(diff) == 0 and len(ia) == len(ib):
        where = "identical"
    else:
        k = diff[0] if len(diff) else n
        if k < n:
            where = (f"pos {k:4d} x {ta['x_before'][ia[k]]:4d}: {NAMES[ta['action'][ia[k]]]:6s}->{NAMES[tb['action'][ib[k]]]:6s}"
                     f"{' (rnd)' if tb['random'][ib[k]] else ''}")
        else:
            where = f"pos {k:4d}: one game ended earlier"
    d = eb["max_x"] - ea["max_x"]
    print(f"ep {e:2d}: {ea['max_x']:4d} -> {eb['max_x']:4d} ({d:+5d}) {eb['end']:10s} | first difference {where}")
print(f"score {ra['score']} -> {rb['score']}")
