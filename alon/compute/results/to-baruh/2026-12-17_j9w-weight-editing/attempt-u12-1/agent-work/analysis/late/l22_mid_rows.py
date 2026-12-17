"""All decisions at x 1140-1290 in both calls: state, greedy (try1), a_pref, the gap RA/RAB needs to become greedy,
and the pre-activations / activations of units 399 and 421 (try1). Used to size a possible 'jump on the mid blocks' unit.
Usage: python work/analysis/late/l22_mid_rows.py"""
import numpy as np
from latelib import load, short, HERE

for call in (0, 1):
    res, tr, z = load(call)
    c = dict(np.load(HERE / f"cache_{call:03d}.npz"))
    r = c["rows"]
    x = tr["x_before"][r]
    m = np.flatnonzero((x >= 1140) & (x < 1290))
    print(f"=== call {call}")
    for j in m:
        i = r[j]
        q = c["q"][j]
        g = q.argmax()
        need = q[g] - max(q[2], q[4])
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        print(f" e{tr['episode'][i]:2d} s{tr['step'][i]:4d} x{x[j]:5d} ft{z['mario_row_bottom'][i]:3d}{st}{'J' if z['can_jump'][i] else ' '}"
              f" act {short(tr['action'][i]):3s}{'*' if tr['random'][i] else ' '} greedy {short(g):3s} aP {z['a_pref'][i]:+6.2f} "
              f"needRA/RAB {need:5.2f} | pre399 {c['pre'][j,399]:+6.1f} pre421 {c['pre'][j,421]:+6.1f}")
