"""Compressed per-game story between two x positions (statistics of recorded games, for understanding only).
usage: story.py CALL X0 X1 [games...]      x/scroll:height action ; xN = N equal decisions in a row"""
import sys, json
import numpy as np
sys.path.insert(0, 'work')
from util import load_trace
call, x0, x1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
games = [int(g) for g in sys.argv[4:]]
t = load_trace(call)
tr = dict(np.load(f'work/track_{call:03d}.npz'))
s = np.load(f'work/scroll_{call:03d}.npy')
res = json.load(open(f"log/calls/{call:03d}/result.json"))
ep, x, a, rnd, r = t['episode'], t['x_before'], t['action'], t['random'], tr['row']
for e in range(len(res['episodes'])):
    if games and e not in games:
        continue
    idx = np.flatnonzero((ep == e) & (x >= x0) & (x <= x1))
    if len(idx) == 0:
        continue
    out = []; k = 0
    while k < len(idx):
        i = idx[k]; j = k
        while j + 1 < len(idx) and abs(x[idx[j + 1]] - x[i]) <= 1 and a[idx[j + 1]] == a[i] and not rnd[idx[j + 1]]:
            j += 1
        h = '--' if r[i] < 0 else str(69 - r[i])
        act = 'A' if a[i] == 4 else ('.' if a[i] == 3 else 'r' + str(a[i]))
        tag = f"{x[i]}/{s[i]:.0f}:{h}{act}{'*' if rnd[i] else ''}"
        if j - k >= 3:
            tag += f"x{j - k + 1}"; k = j + 1
        else:
            k += 1
        out.append(tag)
    info = res['episodes'][e]
    print(f"ep {e:2d} max {info['max_x']:4d} {info['end'][:4]} | " + ' '.join(out))
