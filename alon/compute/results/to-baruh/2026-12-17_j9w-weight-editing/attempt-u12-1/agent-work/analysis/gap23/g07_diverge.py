"""First decision where two calls differ, per game (same random start and random schedule per decision index, so the
games are identical up to the first decision whose chosen action differs). Also, for call 3 (try3a = try2 with the
9.bias of the four Left actions lowered by 5.0), the try2 greedy action on the call-3 states is exactly
argmax(q + 5 * isLeft), so we can list where try2 would have chosen Left in call 3's own trajectory.
Usage: python work/analysis/gap23/g07_diverge.py CALL_A CALL_B"""
import sys
import numpy as np
from g23lib import load, SHORT, HOLDS_L, vstate

ca, cb = int(sys.argv[1]), int(sys.argv[2])
ra, ta, za = load(ca)
rb, tb, zb = load(cb)
for e in range(30):
    ma = np.flatnonzero(ta["episode"] == e)
    mb = np.flatnonzero(tb["episode"] == e)
    sa = dict(zip(ta["step"][ma], ma))
    sb = dict(zip(tb["step"][mb], mb))
    common = sorted(set(sa) & set(sb))
    first = None
    for s in common:
        i, j = sa[s], sb[s]
        if ta["action"][i] != tb["action"][j]:
            first = s
            break
    if first is None:
        print(f"e{e:2d}: identical over {len(common)} common decisions (max {ra['episodes'][e]['max_x']} / {rb['episodes'][e]['max_x']})")
        continue
    i, j = sa[first], sb[first]
    print(f"e{e:2d}: first difference s{first} x{ta['x_before'][i]} ft{za['mario_row_bottom'][i]}{vstate(za, i)} "
          f"c{ca} {SHORT[ta['action'][i]]}{'*' if ta['random'][i] else ''} vs c{cb} {SHORT[tb['action'][j]]}{'*' if tb['random'][j] else ''}"
          f"  (max {ra['episodes'][e]['max_x']} -> {rb['episodes'][e]['max_x']})")
