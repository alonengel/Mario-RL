"""Statistic over recorded games: outcome of the first jump started in [xa, xb], by take-off x (4 px bins) and by
the number of decisions A was held.  usage: hoptab.py xa xb x_dead x_after [first_call]"""
import sys, json
import numpy as np
from collections import defaultdict
sys.path.insert(0, 'work')
from util import load_trace
xa, xb, xdead, xafter = [int(v) for v in sys.argv[1:5]]
c0 = int(sys.argv[5]) if len(sys.argv) > 5 else 3
tab = defaultdict(lambda: [0, 0, 0, 0])
nop = []
for call in range(c0, 13):
    t = load_trace(call); s = np.load(f'work/scroll_{call:03d}.npy')
    res = json.load(open(f'log/calls/{call:03d}/result.json'))
    ep, x, a = t['episode'], t['x_before'], t['action']
    A = np.isin(a, [2, 4, 5, 7, 9])
    for e in range(30):
        idx = np.flatnonzero(ep == e); mx = res['episodes'][e]['max_x']
        if mx < xa + 10:
            continue
        ks = [k for k in range(1, len(idx)) if A[idx[k]] and not A[idx[k - 1]] and xa <= x[idx[k]] <= xb]
        if not ks:
            nop.append((call, e, mx)); continue
        k = ks[0]; h = 0
        while k + h < len(idx) and A[idx[k + h]]:
            h += 1
        if x[idx[k]] - x[idx[k - 1]] < 10:
            continue                      # not at full speed
        o0 = x[idx[k]] - s[idx[k]]
        q = idx[x[idx] >= xafter]
        o1 = (x[q[0]] - s[q[0]]) if len(q) else None
        died = mx < xdead
        clip = (o1 is not None) and (o1 - o0 >= 5)
        key = ((int(x[idx[k]]) // 4) * 4, min(h, 4))
        tab[key][0] += 1; tab[key][1] += int(died); tab[key][2] += int(clip); tab[key][3] += int(not died and not clip)
print('take-off bin, hold: [n, died before x %d, x-scroll grew by 5+, clean]' % xdead)
for key in sorted(tab):
    print('  ', key, tab[key])
print('no press in the range:', len(nop), nop[:12])
