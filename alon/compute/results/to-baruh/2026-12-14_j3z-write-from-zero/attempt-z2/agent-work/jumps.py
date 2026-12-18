"""Empirical jump table from a trace: for every jump that starts on the ground row 10 and ends on row 10,
group by the action sequence while rising and show the row sequences. Statistics only."""
import sys
from collections import Counter, defaultdict
import numpy as np
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz")
ep, step, x, act, pic = t["episode"], t["step"], t["x_before"], t["action"], t["picture"]
def mrow(p):
    ys = np.nonzero(p == 3)[0]
    return int(ys.max()) if len(ys) else -1
rows = np.array([mrow(p) for p in pic])
n = len(ep)
table = defaultdict(Counter)
i = 1
while i < n - 1:
    if ep[i] == ep[i-1] == ep[min(i+1, n-1)] and rows[i] == 10 and rows[i-1] == 10 and act[i] == 1 and rows[i+1] == 9:
        j = i + 1
        while j < n and ep[j] == ep[i] and rows[j] != 10 and rows[j] != -1 and j - i < 30:
            j += 1
        if j < n and ep[j] == ep[i] and rows[j] == 10:
            seq = rows[i:j+1]
            acts = act[i:j]
            # number of leading A decisions
            k = 0
            while k < len(acts) and acts[k] == 1:
                k += 1
            dx = x[j] - x[i]
            table[k][(tuple(int(v) for v in seq), int(dx))] += 1
        i = j
    else:
        i += 1
for k in sorted(table):
    print(f"== {k} leading A decisions: {sum(table[k].values())} jumps")
    for (seq, dx), c in table[k].most_common(8):
        print(f"   x{c:3d} air {len(seq)-1:2d} dx {dx:4d} rows {' '.join(map(str, seq))}")
